"""
Alpha Engine - Alpha引擎
将事件转换为连续Alpha分数
"""
from typing import List, Dict, Optional
import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("alpha_engine", "datahub")


class AlphaEngine:
    """
    Alpha引擎
    将离散事件转换为连续Alpha分数
    """
    
    @staticmethod
    def event_to_alpha(event_df: pl.DataFrame, event_col: str = 'event') -> pl.DataFrame:
        """
        将事件转换为Alpha分数
        
        Args:
            event_df: 包含事件的DataFrame
            event_col: 事件列名
            
        Returns:
            包含Alpha分数的DataFrame
        """
        df = event_df.with_columns([
            pl.col(event_col)
            .rank('ordinal')
            .over('date')
            .alias(f'{event_col}_alpha')
        ])
        
        return df
    
    @staticmethod
    def compute_alpha_score(df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        """
        计算综合Alpha分数
        
        Args:
            df: 包含因子值的DataFrame
            factor_cols: 因子列名列表
            
        Returns:
            包含Alpha分数的DataFrame
        """
        # 简单平均组合
        alpha_expr = sum(pl.col(c) for c in factor_cols) / len(factor_cols)
        
        df = df.with_columns([
            alpha_expr.alias('alpha_score')
        ])
        
        return df
    
    @staticmethod
    def normalize_alpha(df: pl.DataFrame, alpha_col: str = 'alpha_score') -> pl.DataFrame:
        """
        标准化Alpha分数（横截面rank）
        
        Args:
            df: 包含Alpha分数的DataFrame
            alpha_col: Alpha列名
            
        Returns:
            标准化后的DataFrame
        """
        df = df.with_columns([
            pl.col(alpha_col)
            .rank('ordinal')
            .over('date')
            .truediv(pl.col(alpha_col).count().over('date'))
            .alias(f'{alpha_col}_normalized')
        ])
        
        return df
    
    @staticmethod
    def blend_alphas(df: pl.DataFrame, alpha_cols: List[str], weights: Optional[List[float]] = None) -> pl.DataFrame:
        """
        融合多个Alpha
        
        Args:
            df: 包含多个Alpha的DataFrame
            alpha_cols: Alpha列名列表
            weights: 权重列表
            
        Returns:
            融合后的DataFrame
        """
        if weights is None:
            weights = [1.0 / len(alpha_cols)] * len(alpha_cols)
        
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        
        blend_expr = sum(
            pl.col(c) * w for c, w in zip(alpha_cols, normalized_weights)
        )
        
        df = df.with_columns([
            blend_expr.alias('alpha_blended')
        ])
        
        return df
