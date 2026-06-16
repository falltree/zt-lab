"""
Portfolio Builder - 组合构建器
根据预测构建投资组合
"""
from typing import List, Dict, Optional
import polars as pl

from core.logger import Logger

logger = Logger.get_logger("portfolio_builder", "trainhub")


class PortfolioBuilder:
    """
    组合构建器
    """
    
    def __init__(self, max_position: int = 20, max_single_weight: float = 0.1):
        self.max_position = max_position
        self.max_single_weight = max_single_weight
    
    def build_equal_weight(self, df: pl.DataFrame, score_col: str,
                          n: int = 20) -> pl.DataFrame:
        """
        构建等权组合
        
        Args:
            df: 包含分数的DataFrame
            score_col: 分数列名
            n: 持仓数量
            
        Returns:
            包含权重的DataFrame
        """
        topn = df.sort(score_col, descending=True).head(n)
        
        weight = 1.0 / n
        
        return topn.with_columns([
            pl.lit(weight).alias('weight')
        ])
    
    def build_score_weighted(self, df: pl.DataFrame, score_col: str,
                            n: int = 20) -> pl.DataFrame:
        """
        构建分数加权组合
        
        Args:
            df: 包含分数的DataFrame
            score_col: 分数列名
            n: 持仓数量
            
        Returns:
            包含权重的DataFrame
        """
        topn = df.sort(score_col, descending=True).head(n)
        
        # 归一化分数
        total_score = topn[score_col].sum()
        
        return topn.with_columns([
            (pl.col(score_col) / total_score).alias('weight')
        ])
    
    def build_volatility_adjusted(self, df: pl.DataFrame, score_col: str,
                                  vol_col: str, n: int = 20) -> pl.DataFrame:
        """
        构建波动率调整组合
        
        Args:
            df: 包含分数和波动率的DataFrame
            score_col: 分数列名
            vol_col: 波动率列名
            n: 持仓数量
            
        Returns:
            包含权重的DataFrame
        """
        topn = df.sort(score_col, descending=True).head(n)
        
        # 波动率倒数加权
        inv_vol = 1.0 / topn[vol_col]
        total = inv_vol.sum()
        
        return topn.with_columns([
            (inv_vol / total).alias('weight')
        ])
    
    def apply_weight_constraints(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        应用权重约束
        
        Args:
            df: 包含权重的DataFrame
            
        Returns:
            调整后的DataFrame
        """
        df = df.with_columns([
            pl.when(pl.col('weight') > self.max_single_weight)
            .then(pl.lit(self.max_single_weight))
            .otherwise(pl.col('weight'))
            .alias('weight')
        ])
        
        # 重新归一化
        total = df['weight'].sum()
        df = df.with_columns([
            (pl.col('weight') / total).alias('weight')
        ])
        
        return df
