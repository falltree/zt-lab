"""时间序列交叉验证模块"""

import numpy as np
from .audit_config import AUDIT_CONFIG


def time_series_cv(alpha, ret, splits=None):
    """
    时间序列交叉验证

    Returns:
        dict: CV结果
    """
    if splits is None:
        splits = AUDIT_CONFIG["cv_splits"]

    # 对齐索引
    valid = alpha.notna() & ret.notna()
    alpha_valid = alpha[valid]
    ret_valid = ret[valid]

    n = len(alpha_valid)
    if n < splits * 2:
        return {
            "cv_mean": 0,
            "cv_std": 0,
            "cv_ics": []
        }

    step = max(1, n // splits)

    ics = []

    for i in range(splits - 1):
        train_end = step * (i + 1)
        test_start = step * (i + 1)
        test_end = step * (i + 2)

        # 取出测试区间
        test_alpha = alpha_valid.iloc[test_start:test_end]
        test_ret = ret_valid.iloc[test_start:test_end]

        try:
            ic = test_alpha.corr(test_ret)
            ics.append(ic)
        except:
            continue

    if not ics:
        ics = [0]

    return {
        "cv_mean": np.mean(ics),
        "cv_std": np.std(ics),
        "cv_ics": ics
    }
