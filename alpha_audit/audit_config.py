"""Alpha 审计系统配置 - 快速测试版"""

AUDIT_CONFIG = {
    "permutation_runs": 5,  # 从20减小到5，用于快速测试
    "cv_splits": 3,         # 从5减小到3

    "thresholds": {
        "max_ic": 0.08,
        "min_real_vs_perm": 2.0,
        "min_stability": 0.3,
        "max_ic_std": 0.05
    }
}
