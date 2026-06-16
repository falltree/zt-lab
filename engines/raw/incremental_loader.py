"""
Incremental Loader - 增量加载器（工业级优化版）
检测并加载新增数据，遵循同样的分块处理原则
"""
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, List, Tuple
import polars as pl
import multiprocessing as mp
import gc

from core.path_guard import PathGuard
from core.state_manager import StateManager
from core.logger import Logger

from engines.raw.parser_tdx import parse_daily_txt_file, parse_min5_txt_file
from engines.raw.min60_resampler import resample_min5_to_min60

logger = Logger.get_logger("incremental_loader", "datahub")


def get_latest_date_in_storage(freq: str = "daily") -> Optional[date]:
    """
    获取存储中的最新日期
    
    Args:
        freq: 频率
        
    Returns:
        最新日期
    """
    try:
        storage_path = PathGuard.get_raw_path(freq)
        # 从状态管理器获取更可靠
        last_update = StateManager.get_last_update(f"raw_{freq}")
        if last_update:
            if isinstance(last_update, str):
                try:
                    return date.fromisoformat(last_update)
                except:
                    pass
        
        parquet_files = sorted(Path(storage_path).glob("**/*.parquet"), reverse=True)
        
        if not parquet_files:
            return None
        
        # 读取最新文件获取最大日期
        df = pl.read_parquet(parquet_files[0])
        date_col = 'date' if freq == 'daily' else 'datetime'
        
        if date_col in df.columns:
            if freq == 'daily':
                return df[date_col].max()
            else:
                return df[date_col].max().date()
        
        return None
    
    except Exception as e:
        logger.error(f"Error getting latest date in storage: {e}")
        return None


def get_latest_date_in_source(freq: str = "daily") -> Optional[date]:
    """
    获取源数据中的最新日期
    
    Args:
        freq: 频率
        
    Returns:
        最新日期
    """
    try:
        source_path = PathGuard.get_tdx_raw_path("daily" if freq == "daily" else "5min")
        txt_files = list(Path(source_path).glob("*.txt"))
        
        if not txt_files:
            return None
        
        parse_func = parse_daily_txt_file if freq == "daily" else parse_min5_txt_file
        
        # 尝试读取几个文件获取最大日期
        max_date = None
        for txt_file in txt_files[:20]:  # 检查前20个文件更可靠
            try:
                df = parse_func(txt_file)
                if df is not None and len(df) > 0:
                    date_col = 'date' if freq == 'daily' else 'datetime'
                    file_max_date = df[date_col].max()
                    if freq != 'daily':
                        file_max_date = file_max_date.date()
                    
                    if max_date is None or file_max_date > max_date:
                        max_date = file_max_date
            except:
                continue
        
        return max_date
    
    except Exception as e:
        logger.error(f"Error getting latest date in source: {e}")
        return None


def check_for_updates(freq: str = "daily") -> Tuple[bool, Optional[date], Optional[date]]:
    """
    检查是否有更新
    
    Args:
        freq: 频率
        
    Returns:
        (has_update, stored_date, source_date)
    """
    stored_date = get_latest_date_in_storage(freq)
    source_date = get_latest_date_in_source(freq)
    
    has_update = False
    if source_date is not None:
        if stored_date is None or source_date > stored_date:
            has_update = True
    
    logger.info(f"Check updates for {freq}: stored={stored_date}, source={source_date}, has_update={has_update}")
    
    return has_update, stored_date, source_date


def get_monthly_partitions_for_update(start_date: date, end_date: date) -> List[Tuple[int, int]]:
    """
    获取需要更新的年月分区
    
    Args:
        start_date: 开始日期
        end_date: 结束日期
        
    Returns:
        [(year, month), ...] 列表
    """
    partitions = []
    
    current = date(start_date.year, start_date.month, 1)
    end_month = date(end_date.year, end_date.month, 1)
    
    while current <= end_month:
        partitions.append((current.year, current.month))
        # 下个月
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    
    return partitions


def incremental_update_by_month(freq: str = "daily") -> bool:
    """
    增量更新 - 按月份分块处理（遵循同样原则）
    
    Args:
        freq: 'daily' 或 'min60'
        
    Returns:
        是否成功
    """
    has_update, stored_date, source_date = check_for_updates(freq)
    
    if not has_update:
        logger.info("No update needed")
        return True
    
    if stored_date is None:
        logger.info("No existing data, will do full rebuild")
        return False  # 指示需要全量重建
    
    try:
        # 获取需要更新的月份
        start_date = stored_date + timedelta(days=1)
        target_partitions = get_monthly_partitions_for_update(start_date, source_date)
        logger.info(f"Need to update {len(target_partitions)} month(s): {target_partitions}")
        
        # 获取源文件
        if freq == "min60":
            source_path = PathGuard.get_tdx_raw_path("5min")
        else:
            source_path = PathGuard.get_tdx_raw_path("daily")
            
        txt_files = list(Path(source_path).glob("*.txt"))
        
        if len(txt_files) == 0:
            logger.warning("No source files found")
            return False
        
        # 多进程按股票分片读取
        logger.info(f"Processing {len(txt_files)} files in parallel...")
        with mp.Pool(processes=min(mp.cpu_count(), 8)) as pool:
            if freq == "daily":
                dfs = pool.map(parse_daily_txt_file, txt_files)
            else:
                dfs = pool.map(parse_min5_txt_file, txt_files)
        
        valid_dfs = [df for df in dfs if df is not None and len(df) > 0]
        
        if len(valid_dfs) == 0:
            logger.error("No valid data processed")
            return False
        
        # 内存合并
        combined_df = pl.concat(valid_dfs)
        
        if freq == "min60":
            # 使用优化后的重采样
            from engines.raw.raw_engine import _resample_min5_to_min60_dynamic
            combined_df = _resample_min5_to_min60_dynamic(combined_df)
            if combined_df is None or len(combined_df) == 0:
                logger.error("No min60 data generated")
                return False
        
        # 筛选需要更新的数据
        time_col = "datetime" if freq == "min60" else "date"
        if freq == "min60":
            start_dt = datetime.combine(start_date, datetime.min.time())
            combined_df = combined_df.filter(pl.col(time_col) >= start_dt)
        else:
            combined_df = combined_df.filter(pl.col(time_col) >= start_date)
        
        if len(combined_df) == 0:
            logger.info("No new data found")
            # 仅更新状态
            StateManager.set_last_update(f"raw_{freq}", source_date.isoformat())
            StateManager.save()
            return True
        
        logger.info(f"Found {len(combined_df):,} new records")
        
        # 添加年月列
        combined_df = combined_df.with_columns([
            pl.col(time_col).dt.year().alias("year"),
            pl.col(time_col).dt.month().alias("month")
        ])
        
        # 按月份分区写入 - 每个月单独处理，避免冲突
        for year, month in target_partitions:
            month_df = combined_df.filter(
                (pl.col("year") == year) & 
                (pl.col("month") == month)
            )
            
            if len(month_df) == 0:
                continue
            
            # 读取旧数据合并（如果存在）
            output_path = PathGuard.get_raw_path(freq, year, month)
            old_path = output_path / "data.parquet"
            
            if old_path.exists():
                old_df = pl.read_parquet(old_path)
                # 合并
                month_df_clean = month_df.drop(["year", "month"])
                # 去重
                key_cols = ["symbol", "date"]
                if freq == "min60":
                    key_cols = ["symbol", "datetime"]
                combined = pl.concat([old_df, month_df_clean]).unique(key_cols, keep="last")
                final_df = combined.sort(key_cols)
            else:
                final_df = month_df.drop(["year", "month"])
            
            # 保存
            PathGuard.ensure_dir(output_path)
            final_df.write_parquet(output_path / "data.parquet")
            
            logger.info(f"  Updated {year}-{month:02d}: {len(final_df):,} records")
            
            del month_df, final_df
            if 'old_df' in locals():
                del old_df
            if 'combined' in locals():
                del combined
            gc.collect()
        
        # 更新状态
        StateManager.set_last_update(f"raw_{freq}", source_date.isoformat())
        StateManager.save()
        
        logger.info(f"Incremental update complete for {freq}")
        
        del combined_df, valid_dfs, dfs
        gc.collect()
        
        return True
        
    except Exception as e:
        logger.error(f"Error in incremental update: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False
