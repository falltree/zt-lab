"""数据泄露检测模块"""

import numpy as np


def leakage_check(alpha, ret):
    """
    检测Alpha数据泄露检测

    Args:
        alpha: Alpha因子序列
        ret: 收益率序列

    Returns:
        dict: 泄露检测结果
    """
    # T+0 IC（不应该有）
    try:
        ic_same_day = alpha.corr(ret)
    except:
        ic_same_day = 0

    # T+1 IC（正常）
    try:
        ic_next_day = alpha.shift(1).corr(ret)
    except:
        ic_next_day = 0

    # 泄露判断
    leakage_flag = False
    if not np.isnan(ic_same_day) and not np.isnan(ic_next_day):
        leakage_flag = ic_same_day > ic_next_day * 1.5

    return {
        "ic_same_day": ic_same_day,
        "ic_next_day": ic_next_day,
        "leakage_flag": leakage_flag
    }
