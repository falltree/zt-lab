"""Final Score - 最终综合适应度评分。

fitness = reward - penalty

IC硬约束:
- mean_ic < 0: fitness = 0 (方向错误，直接淘汰)
- mean_ic < IC_FLOOR (0.02): fitness *= (mean_ic / IC_FLOOR) (弱IC大幅降权)
- ic_hit_rate < 0.50: fitness *= 0.5 (IC不稳定)

这防止GA通过选股过拟合获得高Sharpe但低IC的基因组。

reward = w1*annual_return + w2*sharpe + w3*ic + w4*ic_ir + w5*ecology_contribution + w6*diversification_gain
penalty = p1*turnover_penalty + p2*max_drawdown + p3*crowding_penalty + p4*exposure_drift + p5*entropy_collapse + p6*regime_fragility + p7*diversity_penalty
"""
from typing import Dict
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("fitness_final", "trainhub")


class FinalScore:
    """最终综合适应度评分器"""

    W_ANNUAL_RETURN = 0.15
    W_SHARPE = 0.20
    W_IC = 0.20
    W_IC_IR = 0.10
    W_ECOLOGY = 0.20
    W_DIVERSITY = 0.15

    P_TURNOVER = 0.15
    P_DRAWDOWN = 0.25
    P_CROWDING = 0.12
    P_EXPOSURE = 0.08
    P_ENTROPY = 0.13
    P_REGIME = 0.10
    P_DIVERSITY = 0.17

    IC_FLOOR = 0.02
    IC_HIT_RATE_FLOOR = 0.50

    @classmethod
    def compute(cls, genome: Genome, metrics: Dict) -> float:
        """计算最终适应度评分。

        IC硬约束:
        - mean_ic < 0: fitness = 0 (方向错误)
        - mean_ic < IC_FLOOR: fitness按比例降权
        - ic_hit_rate < 0.50: fitness *= 0.5
        """
        reward = (
            cls.W_ANNUAL_RETURN * cls._normalize(metrics.get("annual_return", 0.0), -0.5, 0.5) +
            cls.W_SHARPE * cls._normalize(metrics.get("sharpe", 0.0), -2.0, 4.0) +
            cls.W_IC * cls._normalize(metrics.get("mean_ic", 0.0), -0.1, 0.15) +
            cls.W_IC_IR * cls._normalize(metrics.get("ic_ir", 0.0), -2.0, 4.0) +
            cls.W_ECOLOGY * metrics.get("ecology_score", 0.0) +
            cls.W_DIVERSITY * metrics.get("diversity_gain", 0.0)
        )

        penalty = (
            cls.P_TURNOVER * metrics.get("turnover_penalty", 0.0) +
            cls.P_DRAWDOWN * metrics.get("drawdown_penalty", 0.0) +
            cls.P_CROWDING * metrics.get("crowding_penalty", 0.0) +
            cls.P_EXPOSURE * metrics.get("exposure_drift", 0.0) +
            cls.P_ENTROPY * metrics.get("entropy_collapse", 0.0) +
            cls.P_REGIME * metrics.get("regime_fragility", 0.0) +
            cls.P_DIVERSITY * metrics.get("diversity_penalty", 0.0)
        )

        fitness = reward - penalty

        mean_ic = metrics.get("mean_ic", 0.0)
        ic_hit_rate = metrics.get("ic_hit_rate", 0.5)

        if mean_ic < 0:
            fitness = 0.0
            logger.debug(f"  IC硬约束: mean_ic={mean_ic:+.4f}<0, fitness=0")
        elif mean_ic < cls.IC_FLOOR:
            ic_ratio = mean_ic / cls.IC_FLOOR
            fitness *= ic_ratio
            logger.debug(f"  IC弱约束: mean_ic={mean_ic:+.4f}<{cls.IC_FLOOR}, fitness*={ic_ratio:.2f}")

        if ic_hit_rate < cls.IC_HIT_RATE_FLOOR:
            fitness *= 0.5
            logger.debug(f"  IC不稳定: hit_rate={ic_hit_rate:.1%}<{cls.IC_HIT_RATE_FLOOR:.0%}, fitness*=0.5")

        genome.fitness_score = fitness
        genome.fitness_details = {
            "reward": reward,
            "penalty": penalty,
            "annual_return": metrics.get("annual_return", 0.0),
            "sharpe": metrics.get("sharpe", 0.0),
            "mean_ic": mean_ic,
            "ic_hit_rate": ic_hit_rate,
            "diversity_penalty": metrics.get("diversity_penalty", 0.0),
        }

        return fitness

    @classmethod
    def _normalize(cls, value: float, lo: float, hi: float) -> float:
        """归一化到 [0, 1]"""
        if hi == lo:
            return 0.5
        return max(0.0, min(1.0, (value - lo) / (hi - lo)))
