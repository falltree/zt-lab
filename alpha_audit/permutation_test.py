"""Permutation Test 模块 - Alpha 打假核心"""

import numpy as np
from .audit_config import AUDIT_CONFIG


def permutation_test(alpha, ret, n=None):
    """
    执行 Permutation Test，检验Alpha是否偶然

    Args:
        alpha: Alpha因子序列
        ret: 收益率序列
        n: 随机打乱次数，默认使用AUDIT_CONFIG中配置

    Returns:
        dict: 检验结果
    """
    if n is None:
        n = AUDIT_CONFIG["permutation_runs"]

    # 去除缺失值
    valid = alpha.notna() & ret.notna()
    alpha_valid = alpha[valid]
    ret_valid = ret[valid]

    # 真实IC
    try:
        real_ic = alpha_valid.corr(ret_valid)
    except:
        real_ic = 0

    # 执行打乱
    perm_ics = []
    np.random.seed(42)

    for i in range(n):
        # 生成合法的随机seed (0-2^32-1)
        seed = abs(hash(i)) % (2**32 - 1)
        shuffled_ret = ret_valid.sample(frac=1.0, random_state=seed)
        try:
            perm_ic = np.corrcoef(alpha_valid.values, shuffled_ret.values)[0, 1]
            perm_ics.append(perm_ic)
        except:
            continue

    if not perm_ics:
        perm_ics = [0]

    perm_mean = np.mean(perm_ics)
    perm_std = np.std(perm_ics)

    # Z-score 计算
    zscore = (real_ic - perm_mean) / (perm_std + 1e-6) if perm_std > 0 else 0

    # 判断通过
    pass_flag = zscore > AUDIT_CONFIG["thresholds"]["min_real_vs_perm"]

    return {
        "real_ic": real_ic,
        "perm_mean": perm_mean,
        "perm_std": perm_std,
        "zscore": zscore,
        "pass": pass_flag
    }
