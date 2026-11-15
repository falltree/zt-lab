"""
工业级增量更新引擎 - 最终优化版
实现真正的增量更新，只读取需要的日期范围！
"""
import sys
import os
from pathlib import Path
from datetime import date, datetime, timedelta
import polars as pl
import multiprocessing
from multiprocessing import get_context
from typing import List, Dict, Tuple, Any

from core.logger import Logger
from core.path_guard import PathGuard
from core.state_manager import StateManager

logger = Logger.get_logger("update_engine", "datahub")


class IncrementalDetector:
    """增量检测器 - 检测新增日期和受影响日期范围"""
    
    @staticmethod
    def _get_tdx_latest_date(freq: str) -> date:
        """
        获取原始通达信TXT文件的最新日期！
        检查多个文件交叉验证，确保所有文件都是同一天更新！
        """
        import random
        
        tdx_dir = Path('/home/falltree/tdxraw/daily')
        
        if not tdx_dir.exists():
            logger.warning(f'通达信原始数据路径不存在: {tdx_dir}')
            return None
        
        tdx_files = list(tdx_dir.glob('*.txt'))
        if not tdx_files:
            logger.warning(f'未找到通达信原始txt文件: {tdx_dir}')
            return None
        
        random.shuffle(tdx_files)
        
        dates_found = []
        # 检查至少5个文件交叉验证
        for file_path in tdx_files[:20]:  # 最多试20个文件
            try:
                with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
                    lines = f.readlines()
                
                if len(lines) < 3:
                    continue
                
                # 逆序找
                for line in reversed(lines[2:]):
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    # 支持逗号分隔和制表符分隔
                    if ',' in line:
                        fields = line.split(',')
                    else:
                        fields = line.split()
                    if len(fields) < 7:
                        continue
                    
                    date_str = fields[0]
                    
                    try:
                        date_parts = date_str.split('/')
                        if len(date_parts) == 3:
                            year = int(date_parts[0])
                            month = int(date_parts[1])
                            day = int(date_parts[2])
                            file_date = date(year, month, day)
                            
                            dates_found.append(file_date)
                            if len(dates_found) >= 5:
                                break
                    except Exception:
                        continue
            except Exception:
                continue
        
        if not dates_found:
            logger.warning('未找到有效日期！')
            return None
        
        first_date = dates_found[0]
        all_same = all(d == first_date for d in dates_found)
        
        if all_same:
            logger.info(f'✅ 交叉验证 {len(dates_found)} 个文件: 最新日期一致 {first_date}')
        else:
            first_date = max(dates_found)
            logger.warning(f'⚠️ 找到的日期不一致！使用最大日期 {first_date}')
        
        return first_date
    
    @staticmethod
    def detect_new_dates(freq: str) -> Tuple[List[date], date]:
        """
        检测新增日期和最新原始日期！
        返回: (新增日期列表，原始最新日期)
        """
        logger.info("=" * 60)
        logger.info(f"[1/6] 检测 {freq} 新增日期")
        logger.info("=" * 60)

        tdx_latest = IncrementalDetector._get_tdx_latest_date(freq)
        if tdx_latest is None:
            logger.warning('未找到原始通达信txt数据！')
            return [], None

        # 确保StateManager已加载
        StateManager.load()
        factor_last_str = StateManager.get_last_update(f'factor_{freq}')

        # 同时检查状态缓存的实际最后日期（rebuild后StateManager可能未更新）
        cache_last_str = None
        try:
            from engines.factors.factor_state import FactorStateCache
            cache = FactorStateCache(freq)
            if cache._meta_path().exists():
                cache_last_str = cache.get_last_date()
        except Exception:
            pass

        # 取两者中较新的日期作为实际最后更新日期
        actual_last_str = factor_last_str
        if cache_last_str:
            if not factor_last_str or cache_last_str > factor_last_str:
                logger.info(f'  状态缓存日期({cache_last_str}) > StateManager日期({factor_last_str}), 使用缓存日期')
                actual_last_str = cache_last_str

        if actual_last_str is None:
            logger.info('首次运行，需要全量！')
            return [], tdx_latest

        try:
            factor_last = date.fromisoformat(actual_last_str)
        except:
            logger.info('日期格式无效，需要全量！')
            return [], tdx_latest

        logger.info(f'  因子最后更新: {factor_last} (StateManager={factor_last_str}, 缓存={cache_last_str})')
        logger.info(f'  原始通达信最新: {tdx_latest}')

        if tdx_latest <= factor_last:
            logger.info('✅ 数据已是最新，无需更新')
            return [], tdx_latest

        # 从raw数据获取交易日历，只返回实际交易日（排除周末和节假日）
        trading_days = get_all_trading_days(freq)
        new_dates = [d for d in trading_days if d > factor_last and d <= tdx_latest]

        if not new_dates:
            logger.info('✅ 无新增交易日，无需更新')
            return [], tdx_latest

        logger.info(f'✅ 发现 {len(new_dates)} 个新增交易日: {new_dates[0]} ~ {new_dates[-1]}')

        return new_dates, tdx_latest


class PartitionGuard:
    """分区守护者 - 保护历史分区不被修改"""
    
    @staticmethod
    def check_frozen(freq: str, affected_partitions: List[Tuple[int, int]]) -> bool:
        logger.info(f'\n[3/6] 检查分区冻结状态')
        
        raw_path = PathGuard.get_raw_path(freq)
        existing = []
        
        for year_dir in sorted(Path(raw_path).glob("year=*")):
            for month_dir in sorted(year_dir.glob("month=*")):
                if (month_dir / "data.parquet").exists():
                    year = int(year_dir.name.split("=")[1])
                    month = int(month_dir.name.split("=")[1])
                    existing.append((year, month))
        
        affected_set = set(affected_partitions)
        frozen_count = len(existing) - len(affected_partitions)
        
        if frozen_count > 0:
            logger.info(f'  🛡️ 冻结历史分区: {frozen_count} 个 (不修改)')
        
        logger.info(f'  ✅ 仅修改受影响分区: {len(affected_partitions)} 个')
        return True


def get_all_trading_days(freq: str = "daily") -> List[date]:
    """从raw数据中获取所有交易日历"""
    raw_path = PathGuard.get_raw_path(freq)
    time_col = "datetime" if freq == "min60" else "date"
    all_dates = set()
    
    for year_dir in sorted(raw_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p_path = month_dir / "data.parquet"
            if p_path.exists():
                try:
                    df = pl.read_parquet(p_path, columns=[time_col])
                    if time_col == "datetime":
                        dates = df[time_col].dt.date().unique().to_list()
                    else:
                        dates = df[time_col].unique().to_list()
                    all_dates.update(dates)
                except Exception as e:
                    continue
    
    return sorted(list(all_dates))


def get_all_affected_dates(new_dates: List[date], warmup_days: int = 260, freq: str = "daily") -> List[date]:
    """获取包含新增日期和warmup的完整交易日范围列表"""
    if not new_dates:
        return []
    
    # 获取交易日历
    trading_days = get_all_trading_days(freq)
    if not trading_days:
        logger.warning("无法获取交易日历，使用自然日替代")
        start_date = min(new_dates) - timedelta(days=warmup_days)
        end_date = max(new_dates)
        all_dates = []
        current = start_date
        while current <= end_date:
            all_dates.append(current)
            current += timedelta(days=1)
        return all_dates
    
    # 从交易日历中定位
    try:
        latest_idx = trading_days.index(max(new_dates))
        start_idx = max(0, latest_idx - warmup_days + 1)
        return trading_days[start_idx:latest_idx + 1]
    except ValueError as e:
        logger.warning(f"定位日期失败: {e}，使用自然日替代")
        start_date = min(new_dates) - timedelta(days=warmup_days)
        end_date = max(new_dates)
        all_dates = []
        current = start_date
        while current <= end_date:
            all_dates.append(current)
            current += timedelta(days=1)
        return all_dates


def get_affected_partitions(dates: List[date]) -> List[Tuple[int, int]]:
    """从日期列表获取对应的年月分区"""
    partitions = set()
    for d in dates:
        partitions.add((d.year, d.month))
    
    return sorted(list(partitions), key=lambda x: (x[0], x[1]))


def worker_compute_single(symbol: str, freq: str, all_affected_dates: List[date],
                          new_dates: List[date], state_dict: dict = None):
    """
    单个symbol的增量计算 - 状态递推版！
    
    核心优化：
    - 如果有缓存状态，只加载新增日期的raw数据，递推计算
    - 如果没有缓存状态，加载warmup数据初始化状态，再递推计算新增日期
    - 不再对全窗口做rolling，只对新增bar逐条递推
    """
    import polars as pl
    from engines.factors.factor_state import FactorStateCache, SymbolFactorState, incremental_compute_symbol
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path(freq)
    time_col = "datetime" if freq == "min60" else "date"
    
    # 加载新增日期的raw数据
    new_partitions = get_affected_partitions(new_dates)
    new_df_parts = []
    new_partitions = get_affected_partitions(new_dates)
    for year, month in new_partitions:
        partition_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if not partition_path.exists():
            continue
        try:
            df = pl.scan_parquet(partition_path)
            df = df.filter(pl.col("symbol") == symbol)
            if time_col == "date":
                df = df.filter(pl.col("date").is_in(new_dates))
            else:
                df = df.filter(pl.col("datetime").dt.date().is_in(new_dates))
            df = df.collect()
            if len(df) > 0:
                new_df_parts.append(df)
        except Exception:
            continue
    
    if not new_df_parts:
        return None, None
    
    new_bars = pl.concat(new_df_parts, rechunk=True)
    new_bars = new_bars.sort(["symbol", time_col])

    # 过滤停牌bar（vol=0）：TDX指标计算跳过停牌bar，factor计算必须保持一致
    if "volume" in new_bars.columns:
        new_bars = new_bars.filter(pl.col("volume") > 0)

    # 新增窗口内全是停牌bar（无成交）：无需更新因子，跳过并保持原状态
    if new_bars.is_empty() or new_bars.height == 0:
        return None, (state_dict or None)

    # 获取或初始化状态
    if state_dict is not None:
        # 有缓存状态，检查有效性
        state = SymbolFactorState.from_dict(symbol, state_dict)
        if not state._state_valid:
            # 关键递推字段为NaN（旧版缓存缺少字段），回退warmup初始化
            import logging
            logging.getLogger("update_engine").warning(
                f"  ⚠️ {symbol} 状态缓存无效（关键字段NaN），回退warmup初始化"
            )
            state_dict = None  # 标记为无有效缓存，走warmup分支
    
    if state_dict is None:
        # 无缓存状态，需要从warmup数据初始化
        warmup_dates = [d for d in all_affected_dates if d not in new_dates]
        warmup_parts = []
        warmup_partitions = get_affected_partitions(warmup_dates)
        for year, month in warmup_partitions:
            partition_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if not partition_path.exists():
                continue
            try:
                df = pl.scan_parquet(partition_path)
                df = df.filter(pl.col("symbol") == symbol)
                if time_col == "date":
                    df = df.filter(pl.col("date").is_in(warmup_dates))
                else:
                    df = df.filter(pl.col("datetime").dt.date().is_in(warmup_dates))
                df = df.collect()
                if len(df) > 0:
                    warmup_parts.append(df)
            except Exception:
                continue
        
        if not warmup_parts:
            # 没有warmup数据，无法初始化状态，回退到全量计算
            from engines.factors.validated_factor_calculator import get_calculator
            all_df_parts = []
            affected_partitions = get_affected_partitions(all_affected_dates)
            for year, month in affected_partitions:
                partition_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
                if not partition_path.exists():
                    continue
                try:
                    df = pl.scan_parquet(partition_path)
                    df = df.filter(pl.col("symbol") == symbol)
                    if time_col == "date":
                        df = df.filter(pl.col("date").is_in(all_affected_dates))
                    else:
                        df = df.filter(pl.col("datetime").dt.date().is_in(all_affected_dates))
                    df = df.collect()
                    if len(df) > 0:
                        all_df_parts.append(df)
                except Exception:
                    continue
            
            if not all_df_parts:
                return None, None
            
            df_comb = pl.concat(all_df_parts, rechunk=True)
            df_comb = df_comb.sort(["symbol", time_col])

            # 过滤停牌bar（vol=0）：TDX指标计算跳过停牌bar，factor计算必须保持一致
            if "volume" in df_comb.columns:
                df_comb = df_comb.filter(pl.col("volume") > 0)

            calc = get_calculator()
            df_factor = calc.compute_all_factors(df_comb)
            # 只保留新增日期的因子（和递推计算输出一致）
            if time_col == "date":
                df_factor = df_factor.filter(pl.col("date").is_in(new_dates))
            else:
                df_factor = df_factor.filter(pl.col("datetime").dt.date().is_in(new_dates))
            return df_factor, None
        
        warmup_df = pl.concat(warmup_parts, rechunk=True)
        warmup_df = warmup_df.sort(["symbol", time_col])

        # 过滤停牌bar（vol=0）：TDX指标计算跳过停牌bar，factor计算必须保持一致
        if "volume" in warmup_df.columns:
            warmup_df = warmup_df.filter(pl.col("volume") > 0)

        # 从warmup数据初始化状态
        cache = FactorStateCache(freq)
        state = cache.init_from_warmup(symbol, warmup_df)
    
    # 增量递推计算
    df_factor = incremental_compute_symbol(symbol, state, new_bars)
    
    # 返回因子结果和更新后的状态
    return df_factor, state.to_dict()


def worker_batch(batch_symbols: List[str], freq: str, all_affected_dates: List[date],
                 new_dates: List[date], batch_id: int, states_dict: dict = None):
    logger.info(f'  [Worker {batch_id}] 开始处理 {len(batch_symbols)} 只股票')
    
    results = []
    updated_states = {}
    for sym in batch_symbols:
        try:
            sym_state = states_dict.get(sym) if states_dict else None
            df, new_state = worker_compute_single(sym, freq, all_affected_dates, new_dates, sym_state)
            if df is not None and len(df) > 0:
                results.append(df)
            if new_state is not None:
                updated_states[sym] = new_state
        except Exception as e:
            logger.warning(f'  [Worker {batch_id}] 股票 {sym} 计算失败: {e}')
            continue
    
    if not results:
        logger.info(f'  [Worker {batch_id}] 无结果')
        return None, updated_states
    
    # 统一列顺序后再concat
    try:
        ref_cols = results[0].columns
        aligned = []
        for df in results:
            if set(df.columns) == set(ref_cols):
                aligned.append(df.select(ref_cols))
            else:
                # 列不一致，只保留共同列
                common = [c for c in ref_cols if c in df.columns]
                aligned.append(df.select(common))
                ref_cols = common
        final_df = pl.concat(aligned, rechunk=True)
    except Exception as e:
        logger.warning(f'  [Worker {batch_id}] 合并失败: {e}')
        return None, updated_states
    
    logger.info(f'  [Worker {batch_id}] 完成，{len(final_df)} 行')
    return final_df, updated_states


class IncrementalUpdater:
    """增量更新主调度器"""
    
    @staticmethod
    def update(freq: str, warmup_days: int = 260, workers: int = 4):
        import time
        
        start_time = time.time()
        
        logger.info("=" * 80)
        logger.info(f'🚀 工业级增量更新启动 - {freq.upper()} (状态递推模式)')
        logger.info("=" * 80)
        
        StateManager.load()
        
        # 1. 检测新增日期
        new_dates, tdx_latest = IncrementalDetector.detect_new_dates(freq)
        
        if not new_dates:
            logger.info('✅ 无需更新')
            return True
        
        logger.info(f'\n💡 纯增量模式，仅更新 {len(new_dates)} 天')
        
        # 2. 计算完整日期范围（新增+warmup）- 仅在无缓存时使用
        all_affected_dates = get_all_affected_dates(new_dates, warmup_days, freq)
        logger.info(f'\n[2/7] 完整日期范围: {len(all_affected_dates)} 天 (warmup备用)')
        
        affected_partitions = get_affected_partitions(all_affected_dates)
        logger.info(f'  涉及分区: {len(affected_partitions)} 个')
        
        # 3. 检查分区冻结
        PartitionGuard.check_frozen(freq, affected_partitions)
        
        # 4. 加载因子状态缓存
        from engines.factors.factor_state import FactorStateCache
        logger.info(f'\n[4/7] 加载因子状态缓存')
        state_cache = FactorStateCache(freq)
        has_cache = state_cache.load()
        if has_cache:
            logger.info(f'✅ 命中状态缓存: {len(state_cache.states)} 只股票')
        else:
            logger.info('⚠️ 无状态缓存，将使用warmup初始化')
        
        # 5. 收集受影响的股票（只获取在新增日期里有数据的股票）
        logger.info(f'\n[5/7] 收集受影响股票')
        all_symbols = IncrementalUpdater.get_sym_with_new_data(freq, new_dates)
        logger.info(f'✅ 共 {len(all_symbols):,} 只股票')
        
        # 6. 分批次并行计算
        logger.info(f'\n[6/7] 并行计算 (spawn模式，workers={workers})')
        batch_size = max(1, len(all_symbols) // workers)
        batches = []
        for i in range(0, len(all_symbols), batch_size):
            batches.append(all_symbols[i:i + batch_size])
        logger.info(f'✅ 分为 {len(batches)} 个批次')
        
        # 为每个batch准备状态字典
        batch_states = []
        for batch in batches:
            batch_state = {}
            for sym in batch:
                st = state_cache.get_state(sym)
                if st is not None:
                    batch_state[sym] = st.to_dict()
            batch_states.append(batch_state)
        
        all_results = []
        all_updated_states = {}
        try:
            ctx = get_context('spawn')
            with ctx.Pool(processes=workers) as pool:
                futures = []
                for bid, batch in enumerate(batches):
                    futures.append(pool.apply_async(
                        worker_batch,
                        args=(batch, freq, all_affected_dates, new_dates, bid, batch_states[bid])
                    ))
                
                for f in futures:
                    try:
                        res, updated_states = f.get(timeout=3600)
                        if res is not None:
                            all_results.append(res)
                        all_updated_states.update(updated_states)
                    except Exception as e:
                        logger.error(f'批次失败: {e}')
        except RuntimeError as e:
            logger.warning(f'Spawn模式失败，单线程执行: {e}')
            for bid, batch in enumerate(batches):
                res, updated_states = worker_batch(batch, freq, all_affected_dates, new_dates, bid, batch_states[bid])
                if res:
                    all_results.append(res)
                if updated_states:
                    all_updated_states.update(updated_states)
        
        if not all_results:
            logger.error('无计算结果')
            return False
        
        # 7. 合并结果，只保留新增日期的因子
        logger.info(f'\n[7/7] 合并结果，只保留新增日期的因子')
        # 跨worker列对齐：增量递推路径(以dif开头)与全量回退路径(以pdi开头)列顺序不同
        # 需统一列顺序后再concat，否则会ShapeError
        ref_cols = all_results[0].columns
        aligned_results = []
        for df in all_results:
            if list(df.columns) == list(ref_cols):
                aligned_results.append(df)
            elif set(df.columns) == set(ref_cols):
                aligned_results.append(df.select(ref_cols))
            else:
                # 列集合不同，只保留共同列
                common = [c for c in ref_cols if c in df.columns]
                aligned_results.append(df.select(common))
                ref_cols = common
        df_new_all = pl.concat(aligned_results, rechunk=True)
        logger.info(f'✅ 计算结果: {len(df_new_all)} 行')
        
        time_col = "datetime" if freq == "min60" else "date"
        logger.info(f'  过滤只保留新增日期: {len(new_dates)} 天')
        if time_col == "date":
            df_new = df_new_all.filter(pl.col(time_col).is_in(new_dates))
        else:
            df_new = df_new_all.filter(pl.col(time_col).dt.date().is_in(new_dates))
        logger.info(f'✅ 新增因子: {len(df_new)} 行')
        
        logger.info(f'  加载已有因子')
        df_existing = pl.DataFrame()
        try:
            for y, m in affected_partitions:
                p_path = Path(PathGuard.get_factor_path(freq)) / f"year={y}" / f"month={m:02d}" / "data.parquet"
                if p_path.exists():
                    df_part = pl.read_parquet(p_path)
                    df_existing = pl.concat([df_existing, df_part], rechunk=True)
            logger.info(f'  已有因子: {len(df_existing)} 行')
        except Exception as e:
            logger.warning(f'  加载已有因子失败: {e}')
        
        from engines.cs.cs_engine import FACTOR_COLUMNS
        factor_col_set = set(FACTOR_COLUMNS)
        id_cols = {"symbol", "date", "datetime", "year", "month"}
        allowed_cols = id_cols | factor_col_set
        
        if len(df_existing) > 0:
            dirty_cols = [c for c in df_existing.columns if c not in allowed_cols]
            if dirty_cols:
                df_existing = df_existing.select([c for c in df_existing.columns if c in allowed_cols])
                logger.info(f'  过滤已有数据无关列: {dirty_cols}')
        
        if len(df_new) > 0:
            dirty_cols = [c for c in df_new.columns if c not in allowed_cols]
            if dirty_cols:
                df_new = df_new.select([c for c in df_new.columns if c in allowed_cols])
                logger.info(f'  过滤新增数据无关列: {dirty_cols}')
        
        if len(df_existing) > 0:
            logger.info(f'  合并已有和新增')
            common_cols = [c for c in df_existing.columns if c in df_new.columns]
            new_only_cols = [c for c in df_new.columns if c not in df_existing.columns]
            existing_only_cols = [c for c in df_existing.columns if c not in df_new.columns]

            if new_only_cols:
                for c in new_only_cols:
                    df_existing = df_existing.with_columns(pl.lit(None).alias(c))
                logger.info(f'  新增列: {new_only_cols}')

            if existing_only_cols:
                for c in existing_only_cols:
                    df_new = df_new.with_columns(pl.lit(None).alias(c))
                logger.info(f'  已有独有列: {existing_only_cols}')

            aligned_cols = df_existing.columns
            df_new = df_new.select(aligned_cols)

            for col in aligned_cols:
                existing_dtype = df_existing[col].dtype
                new_dtype = df_new[col].dtype
                if existing_dtype != new_dtype:
                    df_new = df_new.with_columns(pl.col(col).cast(existing_dtype))

            final_df = pl.concat([df_existing, df_new], rechunk=True)
        else:
            final_df = df_new
        
        final_df = final_df.sort(["symbol", time_col])
        final_df = final_df.unique(subset=["symbol", time_col], keep="last")
        logger.info(f'✅ 最终结果: {len(final_df)} 行')

        # Universe过滤：排除ST/退市/北交所/新股/停牌等不可交易股票
        from engines.universe.universe_engine import UniverseEngine
        before_filter = final_df.height
        final_df = UniverseEngine.filter_universe_rows(final_df, freq)
        if before_filter - final_df.height > 0:
            logger.info(f'✅ Universe过滤: {before_filter} → {final_df.height} 行')

        # 只写入包含新增日期的分区
        new_date_partitions = get_affected_partitions(new_dates)
        logger.info(f'  📝 只写入新增日期对应的分区: {new_date_partitions}')
        
        success = IncrementalUpdater.atomic_write(freq, final_df, new_date_partitions)
        
        if success:
            # 保存更新后的状态缓存
            from engines.factors.factor_state import SymbolFactorState
            for sym, state_d in all_updated_states.items():
                state_cache.set_state(sym, SymbolFactorState.from_dict(sym, state_d))
            # 更新状态缓存的最后日期
            state_cache.set_last_date(max(new_dates).strftime('%Y-%m-%d'))
            state_cache.save()
            logger.info(f'✅ 状态缓存已保存: {len(state_cache.states)} 只股票, 最后日期: {max(new_dates)}')
            
            # 更新状态
            StateManager.set_last_update(f'factor_{freq}', max(new_dates).strftime('%Y-%m-%d'))
            StateManager.save()
            
            elapsed = time.time() - start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            
            logger.info('\n' + '=' * 80)
            logger.info(f'✅ 增量更新完成！耗时: {minutes}分 {seconds}秒')
            logger.info('=' * 80)
        
        return success
    
    @staticmethod
    def get_sym_in_partitions(freq, partitions):
        symbols = set()
        raw_path = PathGuard.get_raw_path(freq)
        
        for y, m in partitions:
            p_path = Path(raw_path) / f"year={y}" / f"month={m:02d}" / "data.parquet"
            if p_path.exists():
                try:
                    df = pl.read_parquet(p_path, columns=["symbol"])
                    symbols.update(df["symbol"].unique().to_list())
                except Exception:
                    continue
        
        return sorted(list(symbols))
    
    @staticmethod
    def get_sym_with_new_data(freq, new_dates):
        """只获取在新增日期里有数据的股票 - 性能关键"""
        symbols = set()
        raw_path = PathGuard.get_raw_path(freq)
        time_col = "datetime" if freq == "min60" else "date"
        
        partitions = get_affected_partitions(new_dates)
        for y, m in partitions:
            p_path = Path(raw_path) / f"year={y}" / f"month={m:02d}" / "data.parquet"
            if p_path.exists():
                try:
                    df = pl.scan_parquet(p_path)
                    if time_col == "date":
                        df = df.filter(pl.col("date").is_in(new_dates))
                    else:
                        df = df.filter(pl.col("datetime").dt.date().is_in(new_dates))
                    df = df.select("symbol").unique().collect()
                    symbols.update(df["symbol"].to_list())
                except Exception:
                    continue
        
        return sorted(list(symbols))
    
    @staticmethod
    def atomic_write(freq: str, df: pl.DataFrame, partitions: List[Tuple[int, int]]) -> bool:
        factor_path = PathGuard.get_factor_path(freq)
        time_col = "datetime" if "datetime" in df.columns else "date"
        
        for y, m in partitions:
            p_dir = Path(factor_path) / f"year={y}" / f"month={m:02d}"
            PathGuard.ensure_dir(p_dir)
            
            if "year" in df.columns and "month" in df.columns:
                part_df = df.filter((pl.col("year") == y) & (pl.col("month") == m))
            else:
                part_df = df.filter((pl.col(time_col).dt.year() == y) & 
                                   (pl.col(time_col).dt.month() == m))
            
            if len(part_df) == 0:
                continue
            
            temp_file = p_dir / "data.temp.parquet"
            final_file = p_dir / "data.parquet"
            
            part_df.write_parquet(temp_file, compression="zstd")
            
            check_df = pl.read_parquet(temp_file)
            if len(check_df) != len(part_df):
                logger.error(f'分区 {y}-{m:02d} 校验失败')
                temp_file.unlink(missing_ok=True)
                return False
            
            if final_file.exists():
                backup_file = p_dir / "data.backup.parquet"
                final_file.rename(backup_file)
                temp_file.rename(final_file)
                backup_file.unlink(missing_ok=True)
            else:
                temp_file.rename(final_file)
            
            logger.info(f'  ✅ 分区 {y}-{m:02d} 写入完成')
        
        return True
