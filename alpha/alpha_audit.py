"""
Alpha 预审计 - 简单的初筛，在 WalkForward 之前
支持 Polars DataFrame
"""

import pandas as pd
import numpy as np
import polars as pl
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha.alpha_audit')


def alpha_pre_audit(alpha, data):
    """
    Alpha 预审计 - 在 WalkForward 之前的初筛

    Args:
        alpha: Alpha 因子 (Polars Series)
        data: 数据 (Polars DataFrame)

    Returns:
        bool: True = 通过，False = 被拒绝
    """
    try:
        if isinstance(alpha, pl.Series):
            return _alpha_pre_audit_polars(alpha, data)
        else:
            return _alpha_pre_audit_pandas(alpha, data)

    except Exception as e:
        logger.debug(f"Alpha pre-audit failed: {e}")
        return False


def _alpha_pre_audit_polars(alpha, data):
    """
    Alpha 预审计 - Polars版本
    """
    ret = data['future_return']

    if alpha.null_count() / len(alpha) > 0.3:
        logger.debug("Alpha rejected: too many NaNs")
        return False

    alpha_df = pl.DataFrame({
        'date': data['date'],
        'alpha': alpha,
        'ret': ret
    }).drop_nulls()

    if len(alpha_df) == 0:
        logger.debug("Alpha rejected: no valid data")
        return False

    ic_mean = alpha_df.select(pl.corr('alpha', 'ret')).item()

    if abs(ic_mean) > 0.1:
        logger.debug(f"Alpha rejected: IC = {ic_mean:.4f} too high (leak warning)")
        return False

    if abs(ic_mean) < 0.005:
        logger.debug(f"Alpha rejected: IC = {ic_mean:.4f} too low")
        return False

    ic_df = alpha_df.group_by('date').agg(
        pl.corr('alpha', 'ret').alias('ic')
    )

    if len(ic_df) < 20:
        logger.debug("Alpha rejected: too few dates")
        return False

    ir = ic_df['ic'].mean() / (ic_df['ic'].std() + 1e-8)

    if abs(ir) > 2.0:
        logger.debug(f"Alpha rejected: IR = {ir:.4f} too high")
        return False

    if abs(ir) < 0.1:
        logger.debug(f"Alpha rejected: IR = {ir:.4f} too low")
        return False

    pos_rate = (ic_df['ic'] > 0).mean()

    if pos_rate < 0.4 or pos_rate > 0.9:
        logger.debug(f"Alpha rejected: positive rate = {pos_rate:.2%}")
        return False

    logger.debug(f"Alpha passed pre-audit: IC = {ic_mean:.4f}, IR = {ir:.4f}, pos = {pos_rate:.1%}")
    return True


def _alpha_pre_audit_pandas(alpha, ret):
    """
    Alpha 预审计 - Pandas版本（兼容旧代码）
    """
    if alpha.isna().mean() > 0.3:
        logger.debug("Alpha rejected: too many NaNs")
        return False

    try:
        ic_mean = alpha.corr(ret)
    except Exception:
        ic_mean = 0

    if abs(ic_mean) > 0.1:
        logger.debug(f"Alpha rejected: IC = {ic_mean:.4f} too high (leak warning)")
        return False

    if abs(ic_mean) < 0.005:
        logger.debug(f"Alpha rejected: IC = {ic_mean:.4f} too low")
        return False

    ic_series = alpha.groupby(level=0).corr(ret)

    if len(ic_series) < 20:
        logger.debug("Alpha rejected: too few dates")
        return False

    ir = ic_series.mean() / (ic_series.std() + 1e-8)

    if abs(ir) > 2.0:
        logger.debug(f"Alpha rejected: IR = {ir:.4f} too high")
        return False

    if abs(ir) < 0.1:
        logger.debug(f"Alpha rejected: IR = {ir:.4f} too low")
        return False

    pos_rate = (ic_series > 0).mean()

    if pos_rate < 0.4 or pos_rate > 0.9:
        logger.debug(f"Alpha rejected: positive rate = {pos_rate:.2%}")
        return False

    logger.debug(f"Alpha passed pre-audit: IC = {ic_mean:.4f}, IR = {ir:.4f}, pos = {pos_rate:.1%}")
    return True
