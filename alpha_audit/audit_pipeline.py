"""主审计流程 - Alpha审计系统核心入口"""

from .leakage_checker import leakage_check
from .permutation_test import permutation_test
from .stability_test import stability_test
from .cross_validation import time_series_cv
from .complexity_penalty import complexity_score
from .score import final_score


def audit_alpha(alpha, ret, ic_series, structure_info):
    """
    执行完整的Alpha审计流程

    Args:
        alpha: Alpha因子序列
        ret: 收益率序列
        ic_series: IC时间序列
        structure_info: Alpha结构信息

    Returns:
        dict: 审计结果
    """
    # 1. 数据泄露检测
    leak = leakage_check(alpha, ret)

    # 2. Permutation Test
    perm = permutation_test(alpha, ret)

    # 3. 稳定性测试
    stab = stability_test(ic_series)

    # 4. 交叉验证
    cv = time_series_cv(alpha, ret)

    # 5. 复杂度惩罚
    comp = complexity_score(structure_info)

    # 6. 综合评分
    score = final_score(leak, perm, stab, cv, comp)

    return {
        "leak": leak,
        "perm": perm,
        "stability": stab,
        "cv": cv,
        "complexity": comp,
        "final_score": score,
        "pass": score >= 5
    }


def print_audit_summary(audit_result, indent=0):
    """
    打印审计结果的可读报告
    """
    prefix = "  " * indent
    pass_symbol = "✅" if audit_result["pass"] else "❌"
    print(f"{prefix}=== Alpha 审计结果 {pass_symbol} ===")
    print(f"{prefix}最终评分: {audit_result['final_score']:.1f}")
    print(f"{prefix}IC: {audit_result['perm']['real_ic']:.4f}")
    print(f"{prefix}IR: {audit_result['stability']['stability']:.2f}")
    print(f"{prefix}正率: {audit_result['stability']['pos_rate']:.1%}")
    print(f"{prefix}--- 分项检测 ---")
    print(f"{prefix}  稳定性测试: {'✅' if audit_result['stability']['pass'] else '❌'}")
    print(f"{prefix}  泄露检测: {'✅' if not audit_result['leak']['leakage_flag'] else '❌'}")
    print(f"{prefix}  Permutation Test: {'✅' if audit_result['perm']['pass'] else '❌'}")
    print(f"{prefix}  Permutation Z-score: {audit_result['perm']['zscore']:.2f}")
    print(f"{prefix}  复杂度: {audit_result['complexity']:.1f}")
    if audit_result['cv']['cv_ics']:
        print(f"{prefix}  CV 平均IC: {audit_result['cv']['cv_mean']:.4f}")
