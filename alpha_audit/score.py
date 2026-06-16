"""综合评分模块 - 核心决策"""


def final_score(leak, perm, stab, cv, complexity):
    """
    计算Alpha的最终审计评分

    Args:
        leak: 泄露检测结果
        perm: Permutation Test结果
        stab: 稳定性测试结果
        cv: 交叉验证结果
        complexity: 复杂度分数

    Returns:
        float: 最终分数（>=5表示通过）
    """
    score = 0

    # 泄露（最重要）
    if not leak["leakage_flag"]:
        score += 3

    # Permutation Test
    if perm["pass"]:
        score += 3

    # 稳定性
    if stab["pass"]:
        score += 2

    # 交叉验证
    if cv["cv_mean"] > 0:
        score += 1

    # 复杂度惩罚
    score -= complexity * 0.5

    return score
