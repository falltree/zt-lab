"""复杂度惩罚模块 - 防结构过拟合"""


def complexity_score(alpha_structure):
    """
    计算Alpha的复杂度惩罚分数

    Args:
        alpha_structure: Alpha结构信息dict

    Returns:
        float: 复杂度分数，越高越复杂
    """
    depth = alpha_structure.get("depth", 1)
    num_factors = alpha_structure.get("n_factors", 1)
    num_ops = alpha_structure.get("n_ops", 1)

    score = depth * 0.4 + num_factors * 0.3 + num_ops * 0.3

    return score
