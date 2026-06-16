"""稳定性测试模块 - Regime 依赖检测"""

import numpy as np


def stability_test(ic_series):
    """
    检验Alpha的稳定性

    Args:
        ic_series: IC时间序列（按日期分组）

    Returns:
        dict: 稳定性测试结果
    """
    if len(ic_series) < 10:
        return {
            "ic_mean": 0,
            "ic_std": 0,
            "pos_rate": 0,
            "regime_ic": [],
            "stability": 0,
            "pass": False
        }

    ic_mean = ic_series.mean()
    ic_std = ic_series.std()

    pos_rate = (ic_series > 0).mean()

    # 分段（3段）
    n = len(ic_series)
    split = max(1, n // 3)

    regime_ic = [
        ic_series[:split].mean(),
        ic_series[split:2*split].mean(),
        ic_series[2*split:].mean()
    ]

    stability = ic_mean / (ic_std + 1e-6)

    # 判断通过（任何段IC不低于-0.02）
    pass_flag = min(regime_ic) > -0.02

    return {
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "pos_rate": pos_rate,
        "regime_ic": regime_ic,
        "stability": stability,
        "pass": pass_flag
    }
