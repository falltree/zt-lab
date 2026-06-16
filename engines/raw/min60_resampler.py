"""
Min60 Resampler - 5分钟转60分钟重采样器
将5分钟数据重采样为60分钟数据
"""
from typing import Optional
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("min60_resampler", "datahub")

# 交易时间段
TRADING_SESSIONS = [
    ('09:35', '10:30'),
    ('10:35', '11:30'),
    ('13:05', '14:00'),
    ('14:05', '15:00'),
]


def resample_min5_to_min60(df: pl.DataFrame) -> Optional[pl.DataFrame]:
    """
    将5分钟数据重采样为60分钟数据
    
    Args:
        df: 5分钟数据DataFrame
        
    Returns:
        60分钟数据DataFrame
    """
    if df is None or len(df) == 0:
        return None
    
    try:
        # 添加小时和分钟列
        df = df.with_columns([
            pl.col('datetime').dt.hour().alias('hour'),
            pl.col('datetime').dt.minute().alias('minute'),
            pl.col('datetime').dt.date().alias('date')
        ])
        
        # 创建时间段标识
        df = df.with_columns(
            pl.when(
                (pl.col('hour') == 9) & (pl.col('minute') >= 35) |
                (pl.col('hour') == 10) & (pl.col('minute') <= 30)
            ).then(0)
            .when(
                (pl.col('hour') == 10) & (pl.col('minute') >= 35) |
                (pl.col('hour') == 11) & (pl.col('minute') <= 30)
            ).then(1)
            .when(
                (pl.col('hour') == 13) & (pl.col('minute') >= 5) |
                (pl.col('hour') == 14) & (pl.col('minute') <= 0)
            ).then(2)
            .when(
                (pl.col('hour') == 14) & (pl.col('minute') >= 5) |
                (pl.col('hour') == 15) & (pl.col('minute') <= 0)
            ).then(3)
            .otherwise(None)
            .alias('session')
        )
        
        # 过滤有效时间段
        df = df.filter(pl.col('session').is_not_null())
        
        if len(df) == 0:
            return None
        
        # 按股票和时间段聚合
        result = df.group_by(['symbol', 'date', 'session']).agg([
            pl.col('open').first().alias('open'),
            pl.col('high').max().alias('high'),
            pl.col('low').min().alias('low'),
            pl.col('close').last().alias('close'),
            pl.col('volume').sum().alias('volume'),
            pl.col('amount').sum().alias('amount'),
            pl.col('datetime').last().alias('datetime')  # 使用时间段最后一个数据的时间戳
        ])
        
        # 按日期和股票排序
        result = result.sort(['symbol', 'date', 'session'])
        
        return result
    
    except Exception as e:
        logger.error(f"Error resampling min5 to min60: {e}")
        return None
