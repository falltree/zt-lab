"""
CS Ranker - 横截面排名
横截面数据排名和分位数计算
"""
from typing import List, Optional
import polars as pl

from core.logger import Logger

logger = Logger.get_logger("cs_ranker", "datahub")


class CSRanker:
    """
    横截面排名器
    """
    
    @staticmethod
    def rank(df: pl.DataFrame, cols: List[str], 
             method: str = 'ordinal') -> pl.DataFrame:
        """
        横截面排名
        
        Args:
            df: 数据DataFrame
            cols: 需要排名的列
            method: 排名方法 ('ordinal', 'percent', 'zscore')
            
        Returns:
            包含排名的DataFrame
        """
        result_df = df.clone()
        
        for col in cols:
            if method == 'ordinal':
                result_df = result_df.with_columns([
                    pl.col(col).rank('ordinal').over('date').alias(f'{col}_rank')
                ])
            elif method == 'percent':
                result_df = result_df.with_columns([
                    pl.col(col)
                    .rank('ordinal')
                    .over('date')
                    .truediv(pl.col(col).count().over('date'))
                    .alias(f'{col}_pct')
                ])
            elif method == 'zscore':
                mean = pl.col(col).mean().over('date')
                std = pl.col(col).std().over('date')
                result_df = result_df.with_columns([
                    ((pl.col(col) - mean) / std).alias(f'{col}_zscore')
                ])
        
        return result_df
    
    @staticmethod
    def quantile(df: pl.DataFrame, cols: List[str], 
                 n_quantiles: int = 10) -> pl.DataFrame:
        """
        横截面分位数分组
        
        Args:
            df: 数据DataFrame
            cols: 需要分组的列
            n_quantiles: 分位数数量
            
        Returns:
            包含分位数组的DataFrame
        """
        result_df = df.clone()
        
        for col in cols:
            result_df = result_df.with_columns([
                pl.col(col)
                .qcut(n_quantiles, labels=False)
                .over('date')
                .alias(f'{col}_q{n_quantiles}')
            ])
        
        return result_df
    
    @staticmethod
    def neutralize(df: pl.DataFrame, target_col: str, 
                   factor_cols: List[str]) -> pl.DataFrame:
        """
        中性化（行业/市值中性）
        
        Args:
            df: 数据DataFrame
            target_col: 目标列
            factor_cols: 因子列
            
        Returns:
            包含中性化值的DataFrame
        """
        result_df = df.clone()
        
        # 简单的市值中性：按市值分组后取残差
        if 'mkt_cap' in df.columns:
            # 计算每组的残差
            for col in factor_cols:
                group_mean = pl.col(col).mean().over('mkt_cap_bucket')
                result_df = result_df.with_columns([
                    (pl.col(col) - group_mean).alias(f'{col}_neutral')
                ])
        
        return result_df
    
    @staticmethod
    def winsorize(df: pl.DataFrame, cols: List[str],
                  lower: float = 0.01, upper: float = 0.99) -> pl.DataFrame:
        """
        缩尾处理
        
        Args:
            df: 数据DataFrame
            cols: 需要处理的列
            lower: 下界百分位
            upper: 上界百分位
            
        Returns:
            包含缩尾值的DataFrame
        """
        result_df = df.clone()
        
        for col in cols:
            lower_val = df.select(pl.col(col).quantile(lower)).to_numpy()[0, 0]
            upper_val = df.select(pl.col(col).quantile(upper)).to_numpy()[0, 0]
            
            result_df = result_df.with_columns([
                pl.col(col)
                .clip(lower_val, upper_val)
                .alias(f'{col}_winsor')
            ])
        
        return result_df
