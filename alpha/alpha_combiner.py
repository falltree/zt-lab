"""
Alpha 组合器 - 组合多个有效Alpha（支持Polars）
"""

import pandas as pd
import numpy as np
import polars as pl
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha.alpha_combiner')


def combine_alphas(alphas, ret=None, method='equal'):
    """
    组合多个Alpha（支持Polars）

    Args:
        alphas: Alpha列表 (Polars Series)
        ret: 收益序列（用于基于IC加权）
        method: 'equal' = 等权，'ic' = IC加权，'ir' = IR加权

    Returns:
        pl.Series: 组合后的Alpha
    """
    if not alphas:
        logger.warning("No alphas to combine")
        return None

    logger.info(f"Combining {len(alphas)} alphas with method: {method}")

    if isinstance(alphas[0], pl.Series):
        return _combine_alphas_polars(alphas, ret, method)
    else:
        return _combine_alphas_pandas(alphas, ret, method)


def _combine_alphas_polars(alphas, data, method='equal'):
    """
    Polars版本 - 组合多个Alpha
    """
    n = len(alphas)
    
    if method == 'equal':
        weights = np.ones(n) / n
    elif method == 'ic' and data is not None:
        ret = data['future_return']
        weights = []
        for alpha in alphas:
            try:
                df = pl.DataFrame({'alpha': alpha, 'ret': ret}).drop_nulls()
                ic = df.select(pl.corr('alpha', 'ret')).item()
                weights.append(max(0.01, ic))
            except:
                weights.append(0.1)
        weights = np.array(weights)
        weights = weights / weights.sum()
    else:
        weights = np.ones(n) / n

    combined = pl.Series([0.0] * len(alphas[0]))
    for i, alpha in enumerate(alphas):
        combined = combined + weights[i] * alpha

    # 横截面标准化（关键步骤！）
    if data is not None and 'date' in data.columns:
        df = pl.DataFrame({
            'date': data['date'],
            'combined': combined
        })
        df = df.with_columns([
            (pl.col('combined') - pl.col('combined').mean().over('date')) / 
            (pl.col('combined').std().over('date') + 1e-8)
        ])
        combined = df['combined']

    return combined


def _combine_alphas_pandas(alphas, ret=None, method='equal'):
    """
    Pandas版本 - 组合多个Alpha（兼容旧代码）
    """
    common_index = None
    for alpha in alphas:
        if common_index is None:
            common_index = alpha.index
        else:
            common_index = common_index.intersection(alpha.index)

    if common_index is None or len(common_index) == 0:
        logger.error("No overlapping dates for alphas")
        return None

    aligned_alphas = []
    for alpha in alphas:
        aligned = alpha.loc[common_index]
        aligned_alphas.append(aligned)

    if method == 'equal':
        weights = np.ones(len(aligned_alphas)) / len(aligned_alphas)
    elif method == 'ic' and ret is not None:
        weights = []
        for alpha in aligned_alphas:
            try:
                ic = alpha.corr(ret.loc[alpha.index])
                weights.append(max(0.1, ic))
            except:
                weights.append(0.1)
        weights = np.array(weights)
        weights = weights / weights.sum()
    elif method == 'ir' and ret is not None:
        weights = []
        for alpha in aligned_alphas:
            try:
                ic_series = alpha.groupby(level=0).corr(ret.loc[alpha.index])
                ir = ic_series.mean() / (ic_series.std() + 1e-8)
                weights.append(max(0.1, ir))
            except:
                weights.append(0.1)
        weights = np.array(weights)
        weights = weights / weights.sum()
    else:
        weights = np.ones(len(aligned_alphas)) / len(aligned_alphas)

    combined = pd.Series(0, index=common_index)
    for i, alpha in enumerate(aligned_alphas):
        combined += weights[i] * alpha

    combined = combined.groupby(level=0).transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8)
    )

    logger.info(f"Successfully combined alphas")
    return combined


def combine_multi(alphas, data=None, method='ic'):
    """
    组合多周期Alpha（支持Polars）
    
    Args:
        alphas: Alpha列表
        data: 数据 (Polars DataFrame)
        method: 组合方法
        
    Returns:
        pl.Series: 组合后的Alpha
    """
    logger.info("Combining multi-frequency alphas")
    return combine_alphas(alphas, data, method)
