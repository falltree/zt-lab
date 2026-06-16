"""Stability Score - 生存性评分。

综合Regime Consistency + Cross-era Survival + 传统指标。
"""
import numpy as np
from typing import Dict
from core.logger import Logger

logger = Logger.get_logger("stability_score", "trainhub")


class StabilityScore:
    """生存性评分器"""

    @classmethod
    def compute(cls, regime_result: Dict = None, cross_era_result: Dict = None,
                fitness: float = 0.0) -> Dict:
        """计算综合生存性评分。

        公式:
        stability = 0.25 * sharpe_norm
                  + 0.20 * ic_norm
                  + 0.15 * regime_consistency
                  + 0.15 * cross_era_survival
                  + 0.15 * drawdown_control
                  + 0.10 * min_regime_sharpe_norm
        """
        sharpe = 0.0
        ic = 0.0
        mdd = 1.0
        regime_consistency = 0.0
        cross_era_survival = 0.0
        min_regime_sharpe = 0.0

        if regime_result:
            overall = regime_result.get("overall", {})
            sharpe = overall.get("sharpe", 0.0)
            ic = overall.get("ic", 0.0)
            mdd = overall.get("mdd", 1.0)
            regime_consistency = regime_result.get("regime_consistency", 0.0)

            regime_sharpes = []
            for regime in ["bull", "bear", "sideways", "volatile"]:
                r = regime_result.get(regime, {})
                if isinstance(r, dict):
                    regime_sharpes.append(r.get("sharpe", 0.0))
            min_regime_sharpe = min(regime_sharpes) if regime_sharpes else 0.0

        if cross_era_result:
            cross_era_survival = cross_era_result.get("cross_era_survival", 0.0)

        sharpe_norm = min(1.0, max(0.0, sharpe / 10.0))
        ic_norm = min(1.0, max(0.0, ic / 0.08))
        drawdown_control = max(0.0, 1.0 - mdd * 5.0)
        min_sharpe_norm = min(1.0, max(0.0, min_regime_sharpe / 5.0))

        stability = (
            0.25 * sharpe_norm
            + 0.20 * ic_norm
            + 0.15 * regime_consistency
            + 0.15 * cross_era_survival
            + 0.15 * drawdown_control
            + 0.10 * min_sharpe_norm
        )

        result = {
            "stability_score": round(stability, 4),
            "sharpe": sharpe,
            "ic": ic,
            "mdd": mdd,
            "regime_consistency": regime_consistency,
            "cross_era_survival": cross_era_survival,
            "min_regime_sharpe": round(min_regime_sharpe, 2),
            "drawdown_control": round(drawdown_control, 4),
            "grade": cls._grade(stability),
        }

        logger.info(f"=== Stability Score ===")
        logger.info(f"  Score: {stability:.4f} ({result['grade']})")
        logger.info(f"  Sharpe: {sharpe:.2f} | IC: {ic:.4f} | MDD: {mdd:.4f}")
        logger.info(f"  Regime Consistency: {regime_consistency:.4f}")
        logger.info(f"  Cross-era Survival: {cross_era_survival:.4f}")
        logger.info(f"  Min Regime Sharpe: {min_regime_sharpe:.2f}")

        return result

    @classmethod
    def _grade(cls, score: float) -> str:
        if score >= 0.8:
            return "A+ (机构级)"
        elif score >= 0.65:
            return "A (工业级)"
        elif score >= 0.5:
            return "B (可用级)"
        elif score >= 0.35:
            return "C (脆弱级)"
        else:
            return "D (淘汰级)"
