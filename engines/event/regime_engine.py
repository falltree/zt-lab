"""
Regime Engine - 市场状态引擎
市场状态识别和切换检测
"""
from typing import List, Dict, Optional
import polars as pl

from core.logger import Logger
from core.config_loader import ConfigLoader

logger = Logger.get_logger("regime_engine", "datahub")


class RegimeEngine:
    """
    市场状态引擎
    """
    
    REGIMES = ['trending_up', 'trending_down', 'ranging', 'high_volatility', 'low_volatility']
    
    @staticmethod
    def detect_regime(df: pl.DataFrame) -> pl.DataFrame:
        """
        检测市场状态
        
        Args:
            df: 包含市场数据的DataFrame
            
        Returns:
            包含市场状态的DataFrame
        """
        config = ConfigLoader.load("regimes")
        regimes_config = config.get('regimes', [])
        
        if not regimes_config:
            regimes_config = RegimeEngine._get_default_regimes()
        
        # 计算状态指标
        df = df.with_columns([
            pl.col('close').rolling_mean(20).over('symbol').alias('ma20'),
            pl.col('close').rolling_mean(60).over('symbol').alias('ma60'),
        ])
        
        # 简化的状态判断
        df = df.with_columns([
            pl.when(pl.col('ma20') > pl.col('ma60') * 1.05)
            .then(pl.lit('trending_up'))
            .when(pl.col('ma20') < pl.col('ma60') * 0.95)
            .then(pl.lit('trending_down'))
            .otherwise(pl.lit('ranging'))
            .alias('regime')
        ])
        
        return df
    
    @staticmethod
    def _get_default_regimes() -> List[Dict]:
        """获取默认市场状态定义"""
        return [
            {'name': 'trending_up', 'conditions': ['ma20 > ma60', 'adx > 25']},
            {'name': 'trending_down', 'conditions': ['ma20 < ma60', 'adx > 25']},
            {'name': 'ranging', 'conditions': ['adx < 20']},
        ]
    
    @staticmethod
    def get_regime_weights(df: pl.DataFrame, regime_col: str = 'regime') -> pl.DataFrame:
        """
        获取市场状态权重
        
        Args:
            df: 包含市场状态的DataFrame
            regime_col: 状态列名
            
        Returns:
            包含状态权重的DataFrame
        """
        regime_weights = {
            'trending_up': {'long': 0.7, 'short': 0.2, 'cash': 0.1},
            'trending_down': {'long': 0.2, 'short': 0.7, 'cash': 0.1},
            'ranging': {'long': 0.4, 'short': 0.4, 'cash': 0.2},
            'high_volatility': {'long': 0.3, 'short': 0.3, 'cash': 0.4},
            'low_volatility': {'long': 0.5, 'short': 0.3, 'cash': 0.2},
        }
        
        return df.with_columns([
            pl.col(regime_col).map_dict(regime_weights).alias('regime_weights')
        ])
