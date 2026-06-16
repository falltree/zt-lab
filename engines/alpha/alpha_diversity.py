"""
Alpha Diversity - Alpha多样性分析
分析Alpha之间的相关性
"""
from typing import List, Dict, Tuple
import polars as pl
import numpy as np

from core.logger import Logger

logger = Logger.get_logger("alpha_diversity", "datahub")


class AlphaDiversity:
    """
    Alpha多样性分析器
    """
    
    @staticmethod
    def compute_correlation_matrix(df: pl.DataFrame, alpha_cols: List[str]) -> pl.DataFrame:
        """
        计算Alpha之间的相关性矩阵
        
        Args:
            df: 包含Alpha的DataFrame
            alpha_cols: Alpha列名列表
            
        Returns:
            相关性矩阵DataFrame
        """
        corr_data = []
        
        for i, col1 in enumerate(alpha_cols):
            row = {'alpha1': col1}
            for j, col2 in enumerate(alpha_cols):
                if i == j:
                    row[col2] = 1.0
                elif i < j:
                    corr = df.select(pl.corr(col1, col2)).to_numpy()[0, 0]
                    row[col2] = corr
                else:
                    row[col2] = None
            corr_data.append(row)
        
        return pl.DataFrame(corr_data)
    
    @staticmethod
    def select_diverse_alphas(df: pl.DataFrame, alpha_cols: List[str], 
                            threshold: float = 0.7) -> List[str]:
        """
        选择多样性Alpha（相关性低于阈值）
        
        Args:
            df: 包含Alpha的DataFrame
            alpha_cols: Alpha列名列表
            threshold: 相关性阈值
            
        Returns:
            多样性Alpha列表
        """
        selected = [alpha_cols[0]]
        
        for candidate in alpha_cols[1:]:
            is_diverse = True
            for selected_alpha in selected:
                corr = df.select(pl.corr(candidate, selected_alpha)).to_numpy()[0, 0]
                if abs(corr) > threshold:
                    is_diverse = False
                    break
            
            if is_diverse:
                selected.append(candidate)
        
        logger.info(f"Selected {len(selected)} diverse alphas from {len(alpha_cols)}")
        return selected
    
    @staticmethod
    def compute_entropy(df: pl.DataFrame, alpha_col: str) -> float:
        """
        计算Alpha的信息熵
        
        Args:
            df: 包含Alpha的DataFrame
            alpha_col: Alpha列名
            
        Returns:
            熵值
        """
        values = df.select(pl.col(alpha_col)).to_numpy().flatten()
        hist, _ = np.histogram(values, bins=10)
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log(hist))
        
        return float(entropy)
    
    @staticmethod
    def analyze_diversity(df: pl.DataFrame, alpha_cols: List[str]) -> Dict:
        """
        综合多样性分析
        
        Args:
            df: 包含Alpha的DataFrame
            alpha_cols: Alpha列名列表
            
        Returns:
            分析结果字典
        """
        corr_matrix = AlphaDiversity.compute_correlation_matrix(df, alpha_cols)
        
        avg_corr = 0
        count = 0
        for i in range(len(alpha_cols)):
            for j in range(i + 1, len(alpha_cols)):
                avg_corr += abs(corr_matrix.to_numpy()[i, j + 1])
                count += 1
        
        avg_corr /= count if count > 0 else 1
        
        return {
            'avg_correlation': avg_corr,
            'n_alphas': len(alpha_cols),
            'diversity_score': 1 - avg_corr
        }
