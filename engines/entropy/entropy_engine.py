"""
Entropy Intelligence Engine - 组合熵引擎
衡量组合是否过度集中，动态判断当前市场是否允许集中
"""
import polars as pl
import numpy as np
from typing import Dict, Optional
from core.logger import Logger

logger = Logger.get_logger("entropy_engine", "trainhub")


class EntropyEngine:
    """组合熵引擎 - 衡量组合多样性"""

    @classmethod
    def shannon_entropy(cls, distribution: Dict[str, float]) -> float:
        """
        计算Shannon熵

        H = -Σ p_i * ln(p_i)
        最大熵 = ln(n)，n为类别数
        """
        if not distribution:
            return 0.0

        probs = [v for v in distribution.values() if v > 0]
        if not probs:
            return 0.0

        entropy = -sum(p * np.log(p) for p in probs)
        return float(entropy)

    @classmethod
    def normalized_entropy(cls, distribution: Dict[str, float]) -> float:
        """
        归一化熵 [0, 1]

        1.0 = 完全均匀分布
        0.0 = 完全集中
        """
        n = len(distribution)
        if n <= 1:
            return 0.0

        entropy = cls.shannon_entropy(distribution)
        max_entropy = np.log(n)
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0

    @classmethod
    def compute_style_entropy(cls, style_exposure: Dict[str, float]) -> Dict:
        """
        计算风格熵

        Returns:
            {entropy, normalized_entropy, concentration_level, collapse_risk}
        """
        entropy = cls.shannon_entropy(style_exposure)
        norm_entropy = cls.normalized_entropy(style_exposure)

        # 浓度等级
        if norm_entropy >= 0.85:
            concentration = "balanced"
        elif norm_entropy >= 0.65:
            concentration = "moderate"
        elif norm_entropy >= 0.45:
            concentration = "concentrated"
        else:
            concentration = "collapsed"

        # 塌缩风险
        max_pct = max(style_exposure.values()) if style_exposure else 0
        collapse_risk = "low"
        if max_pct > 0.55:
            collapse_risk = "critical"
        elif max_pct > 0.45:
            collapse_risk = "high"
        elif max_pct > 0.35:
            collapse_risk = "medium"

        return {
            "entropy": entropy,
            "normalized_entropy": norm_entropy,
            "n_styles": len(style_exposure),
            "concentration_level": concentration,
            "collapse_risk": collapse_risk,
            "max_style_pct": max_pct,
        }

    @classmethod
    def compute_factor_entropy(cls, factor_contribution: Dict[str, float],
                                top_n: int = 10) -> Dict:
        """
        计算因子贡献熵

        衡量选股是否过度依赖少数因子
        """
        if not factor_contribution:
            return {"entropy": 0, "normalized_entropy": 0, "top3_pct": 0}

        # 取前N个因子
        top_factors = dict(list(factor_contribution.items())[:top_n])

        entropy = cls.shannon_entropy(top_factors)
        norm_entropy = cls.normalized_entropy(top_factors)

        # 前3因子占比
        top3_pct = sum(list(factor_contribution.values())[:3])

        return {
            "entropy": entropy,
            "normalized_entropy": norm_entropy,
            "top3_pct": top3_pct,
            "top_factor": list(factor_contribution.keys())[0] if factor_contribution else None,
        }

    @classmethod
    def compute_portfolio_entropy(cls, style_exposure: Dict[str, float],
                                   factor_contribution: Dict[str, float],
                                   regime: str = "squeeze") -> Dict:
        """
        综合组合熵评估

        关键：不是固定阈值，而是根据regime动态判断
        - 趋势市场：允许集中（低熵可接受）
        - 震荡市场：必须分散（低熵不可接受）
        """
        style_result = cls.compute_style_entropy(style_exposure)
        factor_result = cls.compute_factor_entropy(factor_contribution)

        # Regime-aware 动态阈值
        regime_thresholds = {
            "strong_trend": {"min_entropy": 0.35, "max_single": 0.60},
            "momentum": {"min_entropy": 0.40, "max_single": 0.55},
            "weak_trend": {"min_entropy": 0.50, "max_single": 0.45},
            "squeeze": {"min_entropy": 0.55, "max_single": 0.40},
            "reversal": {"min_entropy": 0.50, "max_single": 0.45},
            "panic": {"min_entropy": 0.60, "max_single": 0.35},
        }

        thresholds = regime_thresholds.get(regime, regime_thresholds["squeeze"])
        min_entropy = thresholds["min_entropy"]
        max_single = thresholds["max_single"]

        # 综合判断
        style_ok = style_result["normalized_entropy"] >= min_entropy
        max_pct = style_exposure.get(max(style_exposure, key=style_exposure.get), 0) if style_exposure else 0
        single_ok = max_pct <= max_single

        return {
            "style_entropy": style_result,
            "factor_entropy": factor_result,
            "regime": regime,
            "thresholds": thresholds,
            "is_healthy": style_ok and single_ok,
            "needs_diversification": not style_ok or not single_ok,
            "diversification_urgency": "high" if not style_ok and not single_ok
                                       else "medium" if not style_ok or not single_ok
                                       else "low",
        }
