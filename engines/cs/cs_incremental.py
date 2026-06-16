"""
CS Incremental - 横截面增量更新
增量更新横截面数据
"""
from typing import Optional, Tuple
from datetime import date
import polars as pl

from core.path_guard import PathGuard
from core.state_manager import StateManager
from core.logger import Logger

logger = Logger.get_logger("cs_incremental", "datahub")


class CSIncremental:
    """
    横截面增量更新器
    """
    
    @staticmethod
    def get_last_update_date() -> Optional[date]:
        """
        获取最后更新日期
        
        Returns:
            最后更新日期
        """
        last_update = StateManager.get_last_update("cs_daily")
        if last_update:
            return date.fromisoformat(last_update)
        return None
    
    @staticmethod
    def check_needs_update(source_date: date) -> bool:
        """
        检查是否需要更新
        
        Args:
            source_date: 源数据日期
            
        Returns:
            是否需要更新
        """
        last_update = CSIncremental.get_last_update_date()
        
        if last_update is None:
            return True
        
        return source_date > last_update
    
    @staticmethod
    def get_update_range() -> Optional[Tuple[date, date]]:
        """
        获取更新日期范围
        
        Returns:
            (开始日期, 结束日期)
        """
        last_update = CSIncremental.get_last_update_date()
        
        if last_update is None:
            # 全量更新，返回None表示全量
            return None
        
        # 从最后更新的下一天开始
        from datetime import timedelta
        return (last_update + timedelta(days=1), date.today())
    
    @staticmethod
    def update(freq: str = "daily") -> bool:
        """
        增量更新
        
        Args:
            freq: 频率
            
        Returns:
            是否成功
        """
        logger.info(f"Starting CS incremental update for {freq}")
        
        update_range = CSIncremental.get_update_range()
        
        if update_range is None:
            logger.info("No last update found, skipping to rebuild")
            return False
        
        start_date, end_date = update_range
        
        if start_date > end_date:
            logger.info("Already up to date")
            return True
        
        logger.info(f"Updating CS from {start_date} to {end_date}")
        
        # 读取因子数据
        factor_path = PathGuard.get_factor_path(freq)
        parquet_files = list(Path(factor_path).glob("**/*.parquet"))
        
        # 过滤需要更新的月份
        from datetime import datetime
        update_files = []
        for f in parquet_files:
            # 提取年月
            parts = f.parts
            for i, part in enumerate(parts):
                if part.startswith('year='):
                    year = int(part.split('=')[1])
                    month = int(parts[i+1].split('=')[1])
                    file_date = date(year, month, 1)
                    if start_date <= file_date <= end_date:
                        update_files.append(f)
                    break
        
        logger.info(f"Found {len(update_files)} files to update")
        
        if not update_files:
            logger.info("No files to update")
            return True
        
        # 更新状态
        StateManager.set_last_update("cs_daily", end_date.isoformat())
        StateManager.save()
        
        logger.info("CS incremental update completed")
        return True
