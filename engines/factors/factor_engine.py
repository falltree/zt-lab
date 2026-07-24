"""
Factor Engine - 因子调度引擎（重构版）
核心职责：调度、并行、分区管理、数据流控制、哈希检查、回滚
计算逻辑完全通过 Registry 动态加载已验证的因子组
"""
from pathlib import Path
from typing import List, Optional, Tuple, Callable, Dict, Any
import polars as pl
import gc
import shutil
import json
from datetime import date, datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard
from core.state_manager import StateManager
from core.logger import Logger
from engines.factors.validated_factor_calculator import get_calculator
from engines.factors.registry.factor_registry import get_registry

logger = Logger.get_logger("factor_engine", "datahub")

N_WORKERS = 4
STOCKS_PER_WORKER = 500

_worker_calculator = None


def _build_state_worker(batch_symbols, freq, warmup_dates, batch_id):
    """spawn模式worker：为一批symbol构建因子状态缓存"""
    import polars as pl
    from core.path_guard import PathGuard
    from engines.factors.factor_state import FactorStateCache
    from engines.incremental.update_engine import get_affected_partitions
    
    raw_path = PathGuard.get_raw_path(freq)
    time_col = "datetime" if freq == "min60" else "date"
    
    # 加载warmup raw数据
    warmup_partitions = get_affected_partitions(warmup_dates)
    warmup_parts = []
    for y, m in warmup_partitions:
        p = raw_path / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if p.exists():
            try:
                df = pl.read_parquet(p)
                warmup_parts.append(df)
            except Exception:
                continue
    
    if not warmup_parts:
        return {}
    
    warmup_raw = pl.concat(warmup_parts, rechunk=True)
    if time_col == "date":
        warmup_raw = warmup_raw.filter(pl.col("date").is_in(warmup_dates))
    else:
        warmup_raw = warmup_raw.filter(pl.col("datetime").dt.date().is_in(warmup_dates))

    # 过滤停牌bar（vol=0）：与factor计算保持一致，状态缓存不能包含停牌bar
    if "volume" in warmup_raw.columns:
        warmup_raw = warmup_raw.filter(pl.col("volume") > 0)
    
    cache = FactorStateCache(freq)
    result = {}
    
    for sym in batch_symbols:
        sym_df = warmup_raw.filter(pl.col("symbol") == sym).sort(time_col)
        if len(sym_df) == 0:
            continue
        try:
            state = cache.init_from_warmup(sym, sym_df)
            result[sym] = state.to_dict()
        except Exception:
            continue
    
    return result


import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import polars as pl


def _parallel_worker_task(symbols_batch: List[str], freq: str) -> pl.DataFrame:
    import sys
    import os
    import gc
    
    os.environ['POLARS_MAX_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    import polars as pl
    
    from engines.factors.factor_engine import FactorEngine
    
    df = FactorEngine._load_stock_data_for_symbols(symbols_batch, freq)
    
    if len(df) == 0:
        return pl.DataFrame()
    
    from engines.factors.validated_factor_calculator import get_calculator
    calculator = get_calculator()
    df_factors = calculator.compute_all_factors(df)
    
    return df_factors


class FactorEngine:
    """因子调度引擎 - 专注于调度、并行和分区管理"""

    _registry = None
    _calculator = None
    
    @staticmethod
    def _get_registry():
        if FactorEngine._registry is None:
            FactorEngine._registry = get_registry()
        return FactorEngine._registry
    
    @staticmethod
    def _get_calculator():
        if FactorEngine._calculator is None:
            FactorEngine._calculator = get_calculator()
        return FactorEngine._calculator
    
    @staticmethod
    def _check_factor_hashes() -> bool:
        registry = FactorEngine._get_registry()
        
        logger.info("=" * 80)
        logger.info("FACTOR GROUP HASH CHECK")
        logger.info("=" * 80)
        
        validation_results = registry.verify_all_groups()
        
        if not validation_results:
            logger.info("ℹ️ No locked factor groups found, skipping hash check")
            logger.info("=" * 80)
            return True
        
        all_valid = True
        
        for group_name, valid in validation_results.items():
            if not valid:
                logger.error(f"❌ Factor group {group_name}: hash verification FAILED!")
                all_valid = False
            else:
                logger.info(f"✅ Factor group {group_name}: hash verification PASSED")
        
        logger.info("=" * 80)
        if all_valid:
            logger.info("✅ ALL locked factor groups pass hash verification")
        else:
            logger.error("❌ Some locked factor groups FAILED hash verification")
        logger.info("=" * 80)
        
        return all_valid
    
    @staticmethod
    def _get_month_partitions(freq: str = "daily") -> List[Tuple[int, int]]:
        raw_path = PathGuard.get_raw_path(freq)
        partitions = []
        
        if not raw_path.exists():
            return partitions
        
        for year_dir in sorted(raw_path.glob("year=*")):
            year = int(year_dir.name.split("=")[1])
            for month_dir in sorted(year_dir.glob("month=*")):
                month = int(month_dir.name.split("=")[1])
                data_file = month_dir / "data.parquet"
                if data_file.exists():
                    partitions.append((year, month))
        
        return partitions
    
    @staticmethod
    def _get_all_symbols(freq: str = "daily") -> List[str]:
        raw_path = PathGuard.get_raw_path(freq)
        symbols = set()
        
        for year_dir in sorted(raw_path.glob("year=*")):
            for month_dir in sorted(year_dir.glob("month=*")):
                data_file = month_dir / "data.parquet"
                if data_file.exists():
                    df = pl.read_parquet(data_file, columns=["symbol"])
                    symbols.update(df["symbol"].unique().to_list())
        
        return sorted(list(symbols))
    
    @staticmethod
    def _load_stock_data_for_symbols(symbols: List[str], freq: str = "daily") -> pl.DataFrame:
        partitions = FactorEngine._get_month_partitions(freq)
        all_data = []
        
        needed_columns = ["symbol", "open", "high", "low", "close", "volume", "amount"]
        time_col = None
        
        for year, month in partitions:
            raw_path = PathGuard.get_raw_path(freq, year, month)
            data_file = raw_path / "data.parquet"
            
            if not data_file.exists():
                continue
            
            df = pl.read_parquet(data_file)
            df = df.filter(pl.col("symbol").is_in(symbols))
            
            if len(df) == 0:
                continue
            
            if time_col is None:
                time_col = "datetime" if "datetime" in df.columns else "date"
            
            cols_to_keep = [c for c in needed_columns if c in df.columns]
            if time_col not in cols_to_keep:
                cols_to_keep.append(time_col)
            df = df.select(cols_to_keep)
            
            all_data.append(df)
        
        if not all_data:
            return pl.DataFrame()
        
        df_combined = pl.concat(all_data, rechunk=True)
        df_combined = df_combined.sort(["symbol", time_col])

        # 过滤停牌bar（vol=0）：TDX指标计算跳过停牌bar，factor计算必须保持一致
        # 停牌bar的vol=0、amount=0，会污染rolling窗口（如zl12的250bar累计）
        if "volume" in df_combined.columns:
            before = df_combined.height
            df_combined = df_combined.filter(pl.col("volume") > 0)
            removed = before - df_combined.height
            if removed > 0:
                logger.info(f"  过滤停牌bar(vol=0): {before} → {df_combined.height} (removed {removed})")

        return df_combined
    
    @staticmethod
    def _compute_factors_batch(symbols_batch: List[str], freq: str = "daily") -> pl.DataFrame:
        df = FactorEngine._load_stock_data_for_symbols(symbols_batch, freq)
        
        if len(df) == 0:
            return pl.DataFrame()
        
        calculator = FactorEngine._get_calculator()
        df_factors = calculator.compute_all_factors(df)
        
        return df_factors
    
    @staticmethod
    def _save_by_month_partition(df: pl.DataFrame, freq: str = "daily", batch_id: int = 0) -> int:
        if len(df) == 0:
            return 0

        time_col = "datetime" if "datetime" in df.columns else "date"

        if "year" not in df.columns:
            df = df.with_columns(pl.col(time_col).dt.year().alias("year"))
        if "month" not in df.columns:
            df = df.with_columns(pl.col(time_col).dt.month().alias("month"))

        # Universe过滤：排除ST/退市/北交所/新股/停牌等不可交易股票
        # 在保存前过滤，确保factor数据只包含universe过滤后的股票
        from engines.universe.universe_engine import UniverseEngine
        df = UniverseEngine.filter_universe_rows(df, freq)

        if len(df) == 0:
            return 0

        total_records = 0
        for (year, month), group_df in df.group_by(["year", "month"]):
            output_path = PathGuard.get_factor_path(freq, year, month)
            PathGuard.ensure_dir(output_path)
            
            temp_file = output_path / f"data_{batch_id}.parquet"
            group_df.write_parquet(temp_file, compression="zstd")
            total_records += len(group_df)
        
        return total_records
    
    @staticmethod
    def _merge_temp_files(freq: str = "daily") -> int:
        if freq == "daily":
            factor_root = Path("/home/falltree/zt-lab/storage/factors/daily")
            time_col = "date"
        else:
            factor_root = Path("/home/falltree/zt-lab/storage/factors/min60")
            time_col = "datetime"
        
        total_records = 0
        
        if not factor_root.exists():
            logger.warning(f"Factor root directory does not exist: {factor_root}")
            return total_records
        
        for year_dir in sorted(factor_root.glob("year=*")):
            if not year_dir.is_dir():
                continue
            
            for month_dir in sorted(year_dir.glob("month=*")):
                if not month_dir.is_dir():
                    continue
                
                temp_files = sorted(month_dir.glob("data_*.parquet"))
                if not temp_files:
                    continue
                
                dfs = []
                for temp_file in temp_files:
                    try:
                        dfs.append(pl.read_parquet(temp_file))
                    except Exception as e:
                        logger.warning(f"Failed to read temp file {temp_file}: {e}")
                
                if dfs:
                    merged_df = pl.concat(dfs, how="vertical")
                    merged_df = merged_df.unique(subset=["symbol", time_col], keep="last")
                    merged_df.write_parquet(month_dir / "data.parquet", compression="zstd")
                    total_records += len(merged_df)
                    logger.debug(f"Merged {len(temp_files)} temp files for {year_dir.name}/{month_dir.name}")
                
                for temp_file in temp_files:
                    try:
                        temp_file.unlink()
                    except Exception as e:
                        logger.warning(f"Failed to delete temp file {temp_file}: {e}")
        
        return total_records
    
    @staticmethod
    def _build_state_cache(freq: str, all_symbols: List[str]) -> None:
        """
        rebuild后构建因子状态缓存，确保后续增量update能直接使用缓存递推
        
        流程：加载每只股票最近260天的raw数据 → init_from_warmup初始化状态 → 保存缓存
        """
        from engines.factors.factor_state import FactorStateCache
        from engines.incremental.update_engine import get_all_trading_days, get_affected_partitions
        from multiprocessing import get_context
        
        logger.info(f"\n{'=' * 60}")
        logger.info(f"构建 {freq} 因子状态缓存（{len(all_symbols)} 只股票）")
        logger.info(f"{'=' * 60}")
        
        # 获取交易日历
        trading_days = get_all_trading_days(freq)
        if not trading_days:
            logger.warning("无法获取交易日历，跳过状态缓存构建")
            return
        
        # warmup范围：最近260个交易日
        warmup_days = 260
        warmup_dates = trading_days[-warmup_days:] if len(trading_days) >= warmup_days else trading_days
        logger.info(f"  warmup范围: {warmup_dates[0]} ~ {warmup_dates[-1]} ({len(warmup_dates)} 天)")
        
        raw_path = PathGuard.get_raw_path(freq)
        time_col = "datetime" if freq == "min60" else "date"
        warmup_partitions = get_affected_partitions(warmup_dates)
        
        # 预加载warmup分区的raw数据（避免每个worker重复读取）
        warmup_raw_parts = []
        for y, m in warmup_partitions:
            p = raw_path / f"year={y}" / f"month={m:02d}" / "data.parquet"
            if p.exists():
                try:
                    df = pl.read_parquet(p)
                    warmup_raw_parts.append(df)
                except Exception:
                    continue
        
        if not warmup_raw_parts:
            logger.warning("无法加载warmup raw数据，跳过状态缓存构建")
            return
        
        warmup_raw = pl.concat(warmup_raw_parts, rechunk=True)
        # 只保留warmup日期范围
        if time_col == "date":
            warmup_raw = warmup_raw.filter(pl.col("date").is_in(warmup_dates))
        else:
            warmup_raw = warmup_raw.filter(pl.col("datetime").dt.date().is_in(warmup_dates))
        # 过滤停牌bar（vol=0）
        if "volume" in warmup_raw.columns:
            warmup_raw = warmup_raw.filter(pl.col("volume") > 0)
        logger.info(f"  warmup raw数据: {len(warmup_raw)} 行")
        
        # 并行初始化状态
        batch_size = max(1, len(all_symbols) // N_WORKERS)
        batches = [all_symbols[i:i + batch_size] for i in range(0, len(all_symbols), batch_size)]
        
        # 获取warmup数据中的symbol列表（过滤掉没有数据的symbol）
        available_symbols = set(warmup_raw["symbol"].unique().to_list())
        
        cache = FactorStateCache(freq)
        
        try:
            ctx = get_context('spawn')
            with ctx.Pool(processes=N_WORKERS) as pool:
                futures = []
                for bid, batch in enumerate(batches):
                    # 过滤只保留有数据的symbol
                    valid_batch = [s for s in batch if s in available_symbols]
                    if not valid_batch:
                        continue
                    futures.append(pool.apply_async(
                        _build_state_worker,
                        args=(valid_batch, freq, warmup_dates, bid)
                    ))
                
                for f in futures:
                    try:
                        result_states = f.get(timeout=600)
                        for sym, state_dict in result_states.items():
                            from engines.factors.factor_state import SymbolFactorState
                            cache.set_state(sym, SymbolFactorState.from_dict(sym, state_dict))
                    except Exception as e:
                        logger.warning(f"状态缓存构建批次失败: {e}")
        except RuntimeError:
            # spawn模式失败，串行处理
            logger.warning("spawn模式失败，串行构建状态缓存")
            for bid, batch in enumerate(batches):
                valid_batch = [s for s in batch if s in available_symbols]
                if not valid_batch:
                    continue
                result_states = _build_state_worker(valid_batch, freq, warmup_dates, bid)
                for sym, state_dict in result_states.items():
                    from engines.factors.factor_state import SymbolFactorState
                    cache.set_state(sym, SymbolFactorState.from_dict(sym, state_dict))
        
        cache.set_last_date(warmup_dates[-1].strftime('%Y-%m-%d'))
        cache.save()
        logger.info(f"✅ {freq} 状态缓存已构建: {len(cache.states)} 只股票, 最后日期: {warmup_dates[-1]}")
    
    @staticmethod
    def _clean_old_files(freq: str) -> None:
        from pathlib import Path
        if freq == "daily":
            factor_root = Path("/home/falltree/zt-lab/storage/factors/daily")
        else:
            factor_root = Path("/home/falltree/zt-lab/storage/factors/min60")
        
        if not factor_root.exists():
            return
        
        logger.info(f"Cleaning old files for {freq}...")
        for year_dir in factor_root.glob("year=*"):
            if not year_dir.is_dir():
                continue
            for month_dir in year_dir.glob("month=*"):
                if not month_dir.is_dir():
                    continue
                
                for temp_file in month_dir.glob("data_*.parquet"):
                    try:
                        temp_file.unlink()
                        logger.debug(f"Removed old temp file: {temp_file}")
                    except Exception as e:
                        logger.warning(f"Failed to remove {temp_file}: {e}")
                
                data_file = month_dir / "data.parquet"
                if data_file.exists():
                    try:
                        data_file.unlink()
                        logger.debug(f"Removed old data file: {data_file}")
                    except Exception as e:
                        logger.warning(f"Failed to remove {data_file}: {e}")
        
        # 清理因子状态缓存（rebuild后旧缓存与全量重建的因子数据不一致）
        state_file = PathGuard.get_meta_path() / "factor_state" / freq / "state.parquet"
        if state_file.exists():
            try:
                state_file.unlink()
                logger.info(f"Removed stale factor state cache: {state_file}")
            except Exception as e:
                logger.warning(f"Failed to remove state cache {state_file}: {e}")
        
        logger.info(f"Cleanup complete for {freq}")

    @staticmethod
    def rebuild_daily(force: bool = False, parallel: bool = True, skip_hash_check: bool = False) -> bool:
        with ExecutionGuard.enter("factor_engine"):
            logger.info("=" * 80)
            logger.info("Starting daily factor rebuild (SCHEDULER MODE)")
            logger.info("=" * 80)
            
            FactorEngine._clean_old_files("daily")
            
            if not skip_hash_check:
                hash_ok = FactorEngine._check_factor_hashes()
                if not hash_ok:
                    logger.error("❌ Aborting rebuild due to hash verification failure")
                    return False
            
            try:
                all_symbols = FactorEngine._get_all_symbols("daily")
                if not all_symbols:
                    logger.warning("No symbols found")
                    return False
                
                logger.info(f"Found {len(all_symbols):,} total symbols")
                logger.info(f"Processing with {N_WORKERS} workers, {STOCKS_PER_WORKER} stocks per worker")
                
                total_records = 0
                
                batches = []
                for i in range(0, len(all_symbols), STOCKS_PER_WORKER):
                    batches.append(all_symbols[i:i + STOCKS_PER_WORKER])
                
                if parallel and len(batches) > 1:
                    logger.info("Using parallel processing")
                    
                    total_records = FactorEngine._parallel_rebuild(batches, "daily")
                    
                    if total_records == 0:
                        logger.warning("No factor data generated in parallel mode")
                        return False
                else:
                    logger.info("Using serial processing")
                    
                    total_records = FactorEngine._serial_rebuild(batches, "daily")
                    
                    if total_records == 0:
                        logger.warning("No factor data generated in serial mode")
                        return False
                
                logger.info("\n" + "=" * 80)
                logger.info(f"Daily factor rebuild complete!")
                logger.info(f"✓ Total records written: {total_records:,}")
                logger.info("=" * 80)
                
                factor_latest = FactorEngine._get_factor_latest_date("daily")
                if factor_latest:
                    StateManager.set_last_update("factor_daily", factor_latest.strftime("%Y-%m-%d"))
                    logger.info(f"✓ Updated factor_daily state to: {factor_latest.strftime('%Y-%m-%d')}")
                else:
                    logger.warning("Could not get factor latest date, state not updated!")
                StateManager.save()
                
                logger.info("\nStarting daily factor validation...")
                from engines.factors.factor_validator import FactorValidator
                validation_result = FactorValidator.validate_storage("daily")
                
                if validation_result["valid"]:
                    logger.info("✅ Daily factor validation passed!")
                else:
                    logger.warning("⚠️ Daily factor validation warnings/errors:")
                    if validation_result["warnings"]:
                        for warning in validation_result["warnings"][:5]:
                            logger.warning(f"  - {warning}")
                    if validation_result["errors"]:
                        for error in validation_result["errors"][:5]:
                            logger.error(f"  - {error}")
                
                # 构建因子状态缓存（确保后续增量update能直接使用缓存递推）
                FactorEngine._build_state_cache("daily", all_symbols)
                
                return True
            
            except Exception as e:
                logger.error(f"Error rebuilding daily factors: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return False
    
    @staticmethod
    def _parallel_rebuild(batches: List[List[str]], freq: str) -> int:
        total_records = 0
        processed_batches = 0
        max_retries = 2
        timeout_per_stock = 60
        
        import multiprocessing
        ctx = multiprocessing.get_context('spawn')
        
        with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as executor:
            pending_futures = {}
            batch_idx = 0
            batch_retries = {}
            
            for i in range(len(batches)):
                batch_retries[i] = 0
            
            for _ in range(min(N_WORKERS, len(batches))):
                if batch_idx < len(batches):
                    future = executor.submit(_parallel_worker_task, batches[batch_idx], freq)
                    pending_futures[future] = batch_idx
                    batch_idx += 1
            
            while pending_futures:
                current_batch_sizes = [len(batches[pending_futures[f]]) for f in pending_futures]
                if current_batch_sizes:
                    timeout = max(current_batch_sizes) * timeout_per_stock
                else:
                    timeout = 300
                
                for future in as_completed(pending_futures, timeout=timeout + 60):
                    idx = pending_futures[future]
                    del pending_futures[future]
                    processed_batches += 1
                    
                    try:
                        df_factors = future.result(timeout=timeout)
                        if df_factors is not None and len(df_factors) > 0:
                            logger.info(f"  Batch {idx + 1}/{len(batches)}: {len(df_factors):,} records")
                            records_written = FactorEngine._save_by_month_partition(df_factors, freq, idx)
                            total_records += records_written
                            
                            del df_factors
                            gc.collect()
                        else:
                            logger.warning(f"  Batch {idx + 1} returned empty result")
                            
                    except TimeoutError:
                        if batch_retries[idx] < max_retries:
                            batch_retries[idx] += 1
                            logger.warning(f"  Batch {idx + 1} timeout, retrying ({batch_retries[idx]}/{max_retries})...")
                            future = executor.submit(_parallel_worker_task, batches[idx], freq)
                            pending_futures[future] = idx
                            processed_batches -= 1
                        else:
                            logger.error(f"  Batch {idx + 1} timeout after {max_retries} retries, skipping")
                            
                    except Exception as e:
                        if batch_retries[idx] < max_retries:
                            batch_retries[idx] += 1
                            logger.warning(f"  Batch {idx + 1} failed: {e}, retrying ({batch_retries[idx]}/{max_retries})...")
                            future = executor.submit(_parallel_worker_task, batches[idx], freq)
                            pending_futures[future] = idx
                            processed_batches -= 1
                        else:
                            logger.error(f"  Batch {idx + 1} failed after {max_retries} retries: {e}")
                    
                    if batch_idx < len(batches):
                        future = executor.submit(_parallel_worker_task, batches[batch_idx], freq)
                        pending_futures[future] = batch_idx
                        batch_idx += 1
        
        logger.info(f"\nParallel rebuild completed: {processed_batches}/{len(batches)} batches processed")
        
        logger.info("Merging temp files...")
        total_records = FactorEngine._merge_temp_files(freq)
        logger.info(f"✅ Temp files merged, total records: {total_records:,}")
        
        return total_records
    
    @staticmethod
    def _serial_rebuild(batches: List[List[str]], freq: str) -> int:
        total_records = 0
        
        for batch_idx, batch in enumerate(batches):
            logger.info(f"\n--- Processing batch {batch_idx + 1}/{len(batches)}: {len(batch)} symbols ---")
            df_factors = FactorEngine._compute_factors_batch(batch, freq)
            
            if df_factors is not None and len(df_factors) > 0:
                records_written = FactorEngine._save_by_month_partition(df_factors, freq)
                total_records += records_written
                logger.info(f"  Written {records_written:,} records")
            
            del df_factors
            gc.collect()
        
        return total_records
    
    @staticmethod
    def rebuild_min60(force: bool = False, parallel: bool = True, skip_hash_check: bool = False) -> bool:
        with ExecutionGuard.enter("factor_engine"):
            logger.info("=" * 80)
            logger.info("Starting min60 factor rebuild (SCHEDULER MODE)")
            logger.info("=" * 80)
            
            FactorEngine._clean_old_files("min60")
            
            if not skip_hash_check:
                hash_ok = FactorEngine._check_factor_hashes()
                if not hash_ok:
                    logger.error("❌ Aborting rebuild due to hash verification failure")
                    return False
            
            try:
                all_symbols = FactorEngine._get_all_symbols("min60")
                if not all_symbols:
                    logger.warning("No symbols found")
                    return False
                
                logger.info(f"Found {len(all_symbols):,} total symbols")
                logger.info(f"Processing with {N_WORKERS} workers, {STOCKS_PER_WORKER} stocks per worker")
                
                total_records = 0
                
                batches = []
                for i in range(0, len(all_symbols), STOCKS_PER_WORKER):
                    batches.append(all_symbols[i:i + STOCKS_PER_WORKER])
                
                if parallel and len(batches) > 1:
                    logger.info("Using parallel processing")
                    
                    total_records = FactorEngine._parallel_rebuild(batches, "min60")
                    
                    if total_records == 0:
                        logger.warning("No factor data generated in parallel mode")
                        return False
                else:
                    logger.info("Using serial processing")
                    
                    total_records = FactorEngine._serial_rebuild(batches, "min60")
                    
                    if total_records == 0:
                        logger.warning("No factor data generated in serial mode")
                        return False
                
                logger.info("\n" + "=" * 80)
                logger.info(f"Min60 factor rebuild complete!")
                logger.info(f"✓ Total records written: {total_records:,}")
                logger.info("=" * 80)
                
                factor_latest = FactorEngine._get_factor_latest_date("min60")
                if factor_latest:
                    StateManager.set_last_update("factor_min60", factor_latest.strftime("%Y-%m-%d"))
                    logger.info(f"✓ Updated factor_min60 state to: {factor_latest.strftime('%Y-%m-%d')}")
                else:
                    logger.warning("Could not get factor latest date, state not updated!")
                StateManager.save()
                
                logger.info("\nStarting min60 factor validation...")
                from engines.factors.factor_validator import FactorValidator
                validation_result = FactorValidator.validate_storage("min60")
                
                if validation_result["valid"]:
                    logger.info("✅ Min60 factor validation passed!")
                else:
                    logger.warning("⚠️ Min60 factor validation warnings/errors:")
                    if validation_result["warnings"]:
                        for warning in validation_result["warnings"][:5]:
                            logger.warning(f"  - {warning}")
                    if validation_result["errors"]:
                        for error in validation_result["errors"][:5]:
                            logger.error(f"  - {error}")
                
                # 构建因子状态缓存（确保后续增量update能直接使用缓存递推）
                FactorEngine._build_state_cache("min60", all_symbols)
                
                return True
            
            except Exception as e:
                logger.error(f"Error rebuilding min60 factors: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return False
    
    @staticmethod
    def _get_factor_latest_date(freq: str) -> date:
        from core.path_guard import PathGuard
        
        factor_path = PathGuard.get_factor_path(freq)
        time_col = "datetime" if freq == "min60" else "date"
        latest_date = None
        
        for year_dir in sorted(Path(factor_path).glob("year=*"), reverse=True):
            for month_dir in sorted(year_dir.glob("month=*"), reverse=True):
                data_file = month_dir / "data.parquet"
                if data_file.exists():
                    try:
                        df = pl.read_parquet(data_file)
                        if time_col in df.columns:
                            if time_col == "datetime":
                                file_max = df[time_col].dt.date().max()
                            else:
                                file_max = df[time_col].max()
                            if isinstance(file_max, datetime):
                                file_max = file_max.date()
                            if latest_date is None or file_max > latest_date:
                                latest_date = file_max
                                return latest_date
                    except Exception as e:
                        continue
        
        return latest_date
    
    @staticmethod
    def _get_max_window_size() -> int:
        registry = FactorEngine._get_registry()
        max_window = 0
        for group in registry.list_validated_groups():
            if group.window_size > max_window:
                max_window = group.window_size
        return max_window

    @staticmethod
    def _get_backtrack_days() -> int:
        return 270

    @staticmethod
    def update_daily() -> bool:
        from engines.incremental.update_engine import IncrementalUpdater
        return IncrementalUpdater.update("daily", warmup_days=260, workers=5)
    
    @staticmethod
    def update_min60() -> bool:
        from engines.incremental.update_engine import IncrementalUpdater
        return IncrementalUpdater.update("min60", warmup_days=260, workers=5)
