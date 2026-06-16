"""Regime Robustness - 跨Regime稳定性评估。"""
from typing import Dict, List
from core.logger import Logger

logger = Logger.get_logger("regime_robustness", "trainhub")


class RegimeRobustness:
    """跨Regime稳定性评估器"""

    @classmethod
    def compute(cls, regime_scores: Dict[str, float]) -> float:
        """计算跨regime稳定性评分。

        Args:
            regime_scores: {regime_name: fitness_score}

        Returns:
            稳定性评分 (0~1, 越高越稳定)
        """
        if not regime_scores:
            return 0.0

        scores = list(regime_scores.values())
        if len(scores) < 2:
            return 1.0

        import numpy as np
        arr = np.array(scores)

        # 稳定性 = 1 - 变异系数 (越小越稳定)
        mean_score = np.mean(arr)
        if abs(mean_score) < 1e-8:
            return 0.0

        cv = np.std(arr) / abs(mean_score)
        robustness = max(0.0, 1.0 - cv)

        return float(robustness)
