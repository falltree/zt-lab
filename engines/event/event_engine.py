"""
Event Engine - 事件引擎
事件挖掘和事件驱动因子生成
"""
from typing import List, Dict, Optional
import polars as pl

from core.logger import Logger
from core.config_loader import ConfigLoader

logger = Logger.get_logger("event_engine", "datahub")


class EventEngine:
    """
    事件引擎
    """
    
    @staticmethod
    def detect_event(df: pl.DataFrame, event_type: str, 
                    params: Dict = None) -> pl.DataFrame:
        """
        检测事件
        
        Args:
            df: 包含价格数据的DataFrame
            event_type: 事件类型
            params: 事件参数
            
        Returns:
            包含事件标记的DataFrame
        """
        if params is None:
            params = {}
        
        if event_type == "breakout":
            return EventEngine._detect_breakout(df, params)
        elif event_type == "reversal":
            return EventEngine._detect_reversal(df, params)
        elif event_type == "volume_surge":
            return EventEngine._detect_volume_surge(df, params)
        else:
            logger.warning(f"Unknown event type: {event_type}")
            return df.with_columns(pl.lit(0).alias(f'event_{event_type}'))
    
    @staticmethod
    def _detect_breakout(df: pl.DataFrame, params: Dict) -> pl.DataFrame:
        """检测突破事件"""
        window = params.get('window', 20)
        threshold = params.get('threshold', 0.02)
        
        high_max = pl.col('high').rolling_max(window).over('symbol')
        
        return df.with_columns([
            ((pl.col('close') - high_max) / high_max > threshold)
            .cast(pl.Int8)
            .alias('event_breakout')
        ])
    
    @staticmethod
    def _detect_reversal(df: pl.DataFrame, params: Dict) -> pl.DataFrame:
        """检测反转事件"""
        window = params.get('window', 5)
        threshold = params.get('threshold', 0.05)
        
        returns = pl.col('close').pct_change(window)
        
        return df.with_columns([
            (returns < -threshold)
            .cast(pl.Int8)
            .alias('event_reversal')
        ])
    
    @staticmethod
    def _detect_volume_surge(df: pl.DataFrame, params: Dict) -> pl.DataFrame:
        """检测成交量放大事件"""
        window = params.get('window', 20)
        threshold = params.get('threshold', 3.0)
        
        vol_mean = pl.col('volume').rolling_mean(window).over('symbol')
        
        return df.with_columns([
            (pl.col('volume') / vol_mean > threshold)
            .cast(pl.Int8)
            .alias('event_volume_surge')
        ])
    
    @staticmethod
    def compute_event_returns(df: pl.DataFrame, event_col: str, 
                              horizons: List[int]) -> pl.DataFrame:
        """
        计算事件后收益
        
        Args:
            df: 包含事件标记的DataFrame
            event_col: 事件列名
            horizons: 预测窗口列表
            
        Returns:
            包含事件收益的DataFrame
        """
        for h in horizons:
            return_col = f'return_{h}d'
            df = df.with_columns([
                pl.col('close')
                .pct_change(h)
                .over('symbol')
                .alias(return_col)
            ])
        
        return df
