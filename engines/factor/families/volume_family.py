"""
Volume Family - 成交量因子族
包含：vol5, vol10, vol20, vol60, obv, vwap
"""
from typing import List
import polars as pl


class VolumeFamily:
    """
    成交量因子族
    共享 rolling volume 计算路径
    """
    
    @staticmethod
    def get_all_factors() -> List[str]:
        """获取所有成交量因子"""
        return ['vol5', 'vol10', 'vol20', 'vol60', 'obv', 'vwap']
    
    @staticmethod
    def compute_expressions(df: pl.DataFrame) -> List[pl.Expr]:
        """
        计算所有成交量因子
        
        Args:
            df: 包含基本列的DataFrame
            
        Returns:
            Polars表达式列表
        """
        exprs = []
        
        # 成交量移动平均
        for window in [5, 10, 20, 60]:
            exprs.append(
                pl.col('volume')
                .rolling_mean(window_size=window)
                .over('symbol')
                .alias(f'vol{window}')
            )
        
        # OBV (On-Balance Volume)
        price_change = pl.col('close').pct_change().sign()
        obv = (price_change * pl.col('volume')).cumsum().over('symbol')
        exprs.append(obv.alias('obv'))
        
        # VWAP (Volume Weighted Average Price)
        typical_price = (pl.col('high') + pl.col('low') + pl.col('close')) / 3
        vwap = (typical_price * pl.col('volume')).cumsum().over('symbol') / pl.col('volume').cumsum().over('symbol')
        exprs.append(vwap.alias('vwap'))
        
        return exprs
    
    @staticmethod
    def get_shared_dependencies() -> List[str]:
        """
        获取共享依赖
        
        Returns:
            依赖列表
        """
        return ['volume', 'rolling_mean']
