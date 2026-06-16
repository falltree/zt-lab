"""
Factor Incremental - 因子增量更新
支持因子的增量计算和更新
"""
from typing import List, Optional
from datetime import date, datetime, timedelta
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from core.state_manager import StateManager
from engines.raw.raw_engine import RawEngine
from engines.factor.factor_engine import FactorEngine
from engines.factor.factor_partition import FactorPartition


class FactorIncremental:
    """
    因子增量更新器
    只计算和更新新增数据的因子
    """
    
    def __init__(self):
        self.logger = Logger.get_logger("factor_incremental", "datahub")
        self.raw_engine = RawEngine()
        self.factor_engine = FactorEngine()
        self.partition = FactorPartition()
    
    def update_daily(self) -> date:
        """
        增量更新日线因子
        """
        self.logger.info("Starting incremental daily factor update...")
        
        # 获取上次更新时间
        last_factor_date = self.partition.get_latest_date("daily")
        last_raw_date = self.raw_engine.get_latest_date("daily")
        
        if last_factor_date and last_raw_date and last_factor_date >= last_raw_date:
            self.logger.info("Factors already up to date")
            return last_factor_date
        
        # 确定需要更新的起始日期
        # 回滚几天以确保窗口计算完整
        start_offset = timedelta(days=90)  # 覆盖最大窗口
        start_date = (last_factor_date - start_offset) if last_factor_date else None
        
        # 读取原始数据
        self.logger.info(f"Loading raw data from {start_date} to {last_raw_date}")
        raw_df = self.raw_engine.read_daily(start_date, last_raw_date)
        
        if raw_df is None or len(raw_df) == 0:
            self.logger.info("No new data to process")
            return last_factor_date or date.today()
        
        # 计算因子
        self.logger.info("Calculating factors...")
        factor_df = self.factor_engine._calculate_factors(raw_df)
        
        # 确定需要更新的日期范围
        if last_factor_date:
            factor_df = factor_df.filter(pl.col("date") > last_factor_date)
        
        if len(factor_df) == 0:
            self.logger.info("No new factor data to write")
            return last_factor_date or date.today()
        
        # 按分区写入
        factor_df = factor_df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month")
        ])
        
        for (year, month), group in factor_df.group_by(["year", "month"]):
            self.partition.write_partition(
                group.drop(["year", "month"]),
                "daily",
                year,
                month
            )
        
        # 更新状态
        latest_date = factor_df["date"].max()
        StateManager.set_last_update("factor_daily", latest_date)
        
        self.logger.info(f"Daily factors updated to {latest_date}")
        return latest_date
    
    def update_min60(self) -> Optional[date]:
        """
        增量更新60分钟因子
        """
        self.logger.info("Starting incremental min60 factor update...")
        
        # 检查是否有分钟数据
        last_raw_date = self.raw_engine.get_latest_date("min60")
        if last_raw_date is None:
            self.logger.info("No min60 raw data available")
            return None
        
        last_factor_date = self.partition.get_latest_date("min60")
        
        if last_factor_date and last_raw_date and last_factor_date >= last_raw_date:
            self.logger.info("Min60 factors already up to date")
            return last_factor_date
        
        # 读取原始数据
        start_offset = timedelta(days=90)
        start_date = (last_factor_date - start_offset) if last_factor_date else None
        
        self.logger.info(f"Loading min60 raw data from {start_date} to {last_raw_date}")
        raw_df = self.raw_engine.read_min60(start_date, last_raw_date)
        
        if raw_df is None or len(raw_df) == 0:
            self.logger.info("No new min60 data to process")
            return last_factor_date or date.today()
        
        # 计算因子
        self.logger.info("Calculating min60 factors...")
        factor_df = self.factor_engine._calculate_factors(raw_df)
        
        # 过滤新数据
        if last_factor_date:
            factor_df = factor_df.filter(pl.col("date") > last_factor_date)
        
        if len(factor_df) == 0:
            self.logger.info("No new min60 factor data to write")
            return last_factor_date or date.today()
        
        # 按分区写入
        factor_df = factor_df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month")
        ])
        
        for (year, month), group in factor_df.group_by(["year", "month"]):
            self.partition.write_partition(
                group.drop(["year", "month"]),
                "min60",
                year,
                month
            )
        
        latest_date = factor_df["date"].max()
        StateManager.set_last_update("factor_min60", latest_date)
        
        self.logger.info(f"Min60 factors updated to {latest_date}")
        return latest_date
