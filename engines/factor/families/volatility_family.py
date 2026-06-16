"""
Volatility Family - 波动率因子族
包含：std5, std10, std20, std60, atr, bb_width
"""
from typing import List
import polars as pl


class VolatilityFamily:
    """
    波动率因子族
    共享 rolling std 计算路径
    """
    
    @staticmethod
    def get_all_factors() -> List[str]:
        """获取所有波动率因子"""
        return ['std5', 'std10', 'std20', 'std60', 'atr', 'bb_width']
    
    @staticmethod
    def compute_expressions(df: pl.DataFrame) -> List[pl.Expr]:
        """
        计算所有波动率因子
        
        Args:
            df: 包含基本列的DataFrame
            
        Returns:
            Polars表达式列表
        """
        exprs = []
        
        # 收益率的标准差
        returns = pl.col('close').pct_change()
        
        for window in [5, 10, 20, 60]:
            exprs.append(
                returns
                .rolling_std(window_size=window)
                .over('symbol')
                .alias(f'std{window}')
            )
        
        # ATR (Average True Range)
        high_low = pl.col('high') - pl.col('low')
        high_close = (pl.col('high') - pl.col('close')).abs()
        low_close = (pl.col('low') - pl.col('close')).abs()
        tr = pl.when(high_low > high_close).then(high_low).otherwise(high_close)
        tr = pl.when(tr > low_close).then(tr).otherwise(low_close)
        
        exprs.append(
            tr.rolling_mean(14)
            .over('symbol')
            .alias('atr')
        )
        
        # Bollinger Bands Width
        ma20 = pl.col('close').rolling_mean(20).over('symbol')
        std20 = returns.rolling_std(20).over('symbol')
        
        upper = ma20 + 2 * std20 * pl.col('close')
        lower = ma20 - 2 * std20 * pl.col('close')
        
        exprs.append(
            (upper - lower) / ma20
            .alias('bb_width')
        )
        
        return exprs
    
    @staticmethod
    def get_shared_dependencies() -> List[str]:
        """
        获取共享依赖
        
        Returns:
            依赖列表
        """
        return ['close', 'rolling_std', 'atr']
