"""
Factor Partition - 因子分区管理
按年/月分区管理因子数据
"""
from typing import List, Optional, Tuple
from pathlib import Path
from datetime import date, datetime
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger


class FactorPartition:
    """
    因子分区管理器
    按年/月分区组织和管理因子数据
    """
    
    def __init__(self):
        self.logger = Logger.get_logger("factor_partition", "datahub")
    
    def get_partition_path(self, freq: str, year: int, month: int) -> Path:
        """
        获取分区路径
        """
        base_path = PathGuard.get_factor_path(freq)
        return base_path / f"year={year}" / f"month={month:02d}"
    
    def list_partitions(self, freq: str) -> List[Tuple[int, int]]:
        """
        列出所有分区 (year, month)
        """
        base_path = PathGuard.get_factor_path(freq)
        
        if not base_path.exists():
            return []
        
        partitions = []
        for year_dir in base_path.glob("year=*"):
            try:
                year = int(year_dir.name.split("=")[1])
                for month_dir in year_dir.glob("month=*"):
                    try:
                        month = int(month_dir.name.split("=")[1])
                        partitions.append((year, month))
                    except (ValueError, IndexError):
                        continue
            except (ValueError, IndexError):
                continue
        
        return sorted(partitions)
    
    def write_partition(self, df: pl.DataFrame, freq: str, year: int, month: int) -> None:
        """
        写入一个分区
        """
        partition_path = self.get_partition_path(freq, year, month)
        PathGuard.ensure_dir(partition_path)
        
        # 按日期分组，每天一个文件
        df_dated = df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
            pl.col("date").dt.day().alias("day")
        ])
        
        for day in df_dated["day"].unique():
            day_df = df_dated.filter(pl.col("day") == day).drop(["year", "month", "day"])
            if len(day_df) == 0:
                continue
            
            file_path = partition_path / f"{year}{month:02d}{day:02d}.parquet"
            PathGuard.write_parquet(day_df, file_path)
        
        self.logger.info(f"Wrote partition {year}-{month:02d}: {len(df)} records")
    
    def read_partition(self, freq: str, year: int, month: int) -> Optional[pl.DataFrame]:
        """
        读取一个分区
        """
        partition_path = self.get_partition_path(freq, year, month)
        
        if not partition_path.exists():
            return None
        
        dfs = []
        for file in sorted(partition_path.glob("*.parquet")):
            try:
                df = PathGuard.read_parquet(file)
                dfs.append(df)
            except Exception as e:
                self.logger.warning(f"Error reading {file}: {str(e)}")
        
        if not dfs:
            return None
        
        return pl.concat(dfs).sort(["symbol", "date"])
    
    def read_range(self, freq: str, start_date: date, end_date: date) -> Optional[pl.DataFrame]:
        """
        读取日期范围内的因子数据
        """
        self.logger.info(f"Reading factor data: {start_date} to {end_date}")
        
        partitions = self.list_partitions(freq)
        dfs = []
        
        for year, month in partitions:
            # 快速判断该分区是否在时间范围内
            partition_start = date(year, month, 1)
            partition_end = date(year, month + 1, 1) if month < 12 else date(year + 1, 1, 1)
            
            if partition_end <= start_date:
                continue
            if partition_start > end_date:
                continue
            
            # 读取分区并过滤
            df = self.read_partition(freq, year, month)
            if df is not None:
                df_filtered = df.filter(
                    (pl.col("date") >= start_date) & 
                    (pl.col("date") <= end_date)
                )
                if len(df_filtered) > 0:
                    dfs.append(df_filtered)
        
        if not dfs:
            return None
        
        return pl.concat(dfs).sort(["symbol", "date"])
    
    def delete_partition(self, freq: str, year: int, month: int) -> None:
        """
        删除一个分区
        """
        partition_path = self.get_partition_path(freq, year, month)
        
        if partition_path.exists():
            import shutil
            shutil.rmtree(partition_path)
            self.logger.info(f"Deleted partition {year}-{month:02d}")
    
    def get_latest_date(self, freq: str) -> Optional[date]:
        """
        获取最新数据日期
        """
        partitions = self.list_partitions(freq)
        
        if not partitions:
            return None
        
        # 读取最后一个分区获取最新日期
        year, month = partitions[-1]
        df = self.read_partition(freq, year, month)
        
        if df is not None and "date" in df.columns:
            return df["date"].max()
        
        return None
