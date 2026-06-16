"""
Trend Family - 趋势因子族
包含：ma5, ma10, ma20, ma60, adx, trend_strength
"""
from typing import List
import polars as pl


class TrendFamily:
    """
    趋势因子族
    共享 rolling_mean 计算路径
    """
    
    @staticmethod
    def get_all_factors() -> List[str]:
        """获取所有趋势因子"""
        return ['ma5', 'ma10', 'ma20', 'ma60', 'adx', 'trend_strength']
    
    @staticmethod
    def compute_expressions(df: pl.DataFrame) -> List[pl.Expr]:
        """
        计算所有趋势因子
        
        Args:
            df: 包含基本列的DataFrame
            
        Returns:
            Polars表达式列表
        """
        exprs = []
        
        # 共享的 rolling mean 计算
        for window in [5, 10, 20, 60]:
            exprs.append(
                pl.col('close')
                .rolling_mean(window_size=window)
                .over('symbol')
                .alias(f'ma{window}')
            )
        
        # ADX (Average Directional Index)
        # 需要 high, low, close
        high_low = pl.col('high') - pl.col('low')
        high_close = (pl.col('high') - pl.col('close')).abs()
        low_close = (pl.col('low') - pl.col('close')).abs()
        tr = pl.when(high_low > high_close).then(high_low).otherwise(high_close)
        tr = pl.when(tr > low_close).then(tr).otherwise(low_close)
        
        # 简化ADX计算
        exprs.append(
            tr.rolling_mean(14)
            .over('symbol')
            .alias('adx_14')
        )
        
        # 趋势强度
        # (ma20 - ma60) / ma60
        exprs.append(
            (pl.col('ma20') - pl.col('ma60')) / pl.col('ma60')
            .alias('trend_strength')
        )
        
        return exprs
    
    @staticmethod
    def get_shared_dependencies() -> List[str]:
        """
        获取共享依赖
        
        Returns:
            依赖列表
        """
        return ['close', 'rolling_mean']
