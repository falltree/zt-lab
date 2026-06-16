"""
Momentum Family - 动量因子族
包含：mom5, mom10, mom20, mom60, roc
"""
from typing import List
import polars as pl


class MomentumFamily:
    """
    动量因子族
    共享 pct_change 计算路径
    """
    
    @staticmethod
    def get_all_factors() -> List[str]:
        """获取所有动量因子"""
        return ['mom5', 'mom10', 'mom20', 'mom60', 'roc']
    
    @staticmethod
    def compute_expressions(df: pl.DataFrame) -> List[pl.Expr]:
        """
        计算所有动量因子
        
        Args:
            df: 包含基本列的DataFrame
            
        Returns:
            Polars表达式列表
        """
        exprs = []
        
        # 动量 (基于收益率变化)
        for window in [5, 10, 20, 60]:
            exprs.append(
                pl.col('close')
                .pct_change(window)
                .over('symbol')
                .alias(f'mom{window}')
            )
        
        # ROC (Rate of Change)
        exprs.append(
            (pl.col('close') - pl.col('close').shift(20).over('symbol')) 
            / pl.col('close').shift(20).over('symbol')
            .alias('roc')
        )
        
        return exprs
    
    @staticmethod
    def get_shared_dependencies() -> List[str]:
        """
        获取共享依赖
        
        Returns:
            依赖列表
        """
        return ['close', 'pct_change']
