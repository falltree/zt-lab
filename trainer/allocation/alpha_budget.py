from typing import Dict, List, Optional
from core.logger import Logger

logger = Logger.get_logger("alpha_budget", "trainhub")


class AlphaBudget:

    DEFAULT_BUDGET = {
        "volume": {"max_pct": 0.15, "min_features": 3, "max_features": 20},
        "momentum": {"max_pct": 0.15, "min_features": 3, "max_features": 20},
        "trend": {"max_pct": 0.12, "min_features": 2, "max_features": 15},
        "volatility": {"max_pct": 0.10, "min_features": 2, "max_features": 15},
        "microstructure": {"max_pct": 0.08, "min_features": 1, "max_features": 12},
        "reversion": {"max_pct": 0.10, "min_features": 2, "max_features": 15},
        "events": {"max_pct": 0.08, "min_features": 1, "max_features": 15},
        "signals": {"max_pct": 0.06, "min_features": 1, "max_features": 10},
        "freshness": {"max_pct": 0.04, "min_features": 0, "max_features": 8},
        "combinations": {"max_pct": 0.04, "min_features": 0, "max_features": 8},
        "interactions": {"max_pct": 0.04, "min_features": 0, "max_features": 8},
        "regime": {"max_pct": 0.04, "min_features": 0, "max_features": 10},
    }

    def __init__(self, total_budget: int = 150, custom_budget: Optional[Dict] = None):
        self.total_budget = total_budget
        self.budget = dict(self.DEFAULT_BUDGET)
        if custom_budget:
            for family, config in custom_budget.items():
                self.budget[family] = config

    def allocate(
        self,
        family_features: Dict[str, List[str]],
        ic_results: Dict[str, Dict],
    ) -> Dict[str, List[str]]:
        family_ic_scores = {}
        for family, features in family_features.items():
            scored = []
            for feat in features:
                stats = ic_results.get(feat, {})
                ic_mean = stats.get("ic_mean", 0)
                # 只选择正IC特征
                if ic_mean <= 0:
                    continue
                ic_ir = stats.get("ic_ir", 0)
                n_days = stats.get("n_days", 0)
                if n_days < 10 or ic_mean < 0.003:
                    continue
                score = ic_mean * ic_ir
                scored.append((feat, score))
            scored.sort(key=lambda x: x[1], reverse=True)
            family_ic_scores[family] = scored

        allocated = {}
        remaining_budget = self.total_budget

        for family, config in self.budget.items():
            min_feat = config.get("min_features", 0)
            max_feat = config.get("max_features", 10)
            max_pct = config.get("max_pct", 0.10)

            scored = family_ic_scores.get(family, [])
            family_budget = min(
                max_feat,
                max(min_feat, int(self.total_budget * max_pct))
            )
            family_budget = min(family_budget, remaining_budget)

            selected = [feat for feat, _ in scored[:family_budget]]
            allocated[family] = selected
            remaining_budget -= len(selected)

        if remaining_budget > 0:
            all_scored = []
            for family, scored in family_ic_scores.items():
                already = set(allocated.get(family, []))
                for feat, score in scored:
                    if feat not in already:
                        all_scored.append((feat, score, family))
            all_scored.sort(key=lambda x: x[1], reverse=True)

            for feat, score, family in all_scored:
                if remaining_budget <= 0:
                    break
                config = self.budget.get(family, {"max_features": 5})
                if len(allocated.get(family, [])) >= config.get("max_features", 5):
                    continue
                allocated.setdefault(family, []).append(feat)
                remaining_budget -= 1

        total_allocated = sum(len(v) for v in allocated.values())
        logger.info(f"Alpha budget allocated: {total_allocated}/{self.total_budget}")
        for family, features in allocated.items():
            if features:
                pct = len(features) / max(total_allocated, 1) * 100
                logger.info(f"  {family}: {len(features)} features ({pct:.0f}%)")

        return allocated

    def get_regime_weights(self, regime: str) -> Dict[str, float]:
        regime_adjustments = {
            "bull": {
                "momentum": 1.5,
                "trend": 1.3,
                "volume": 0.8,
                "reversion": 0.5,
                "volatility": 0.7,
            },
            "bear": {
                "reversion": 1.5,
                "volatility": 1.3,
                "volume": 1.2,
                "momentum": 0.5,
                "trend": 0.6,
            },
            "sideways": {
                "reversion": 1.3,
                "microstructure": 1.2,
                "volatility": 1.1,
                "momentum": 0.7,
                "trend": 0.8,
            },
        }

        adjustments = regime_adjustments.get(regime, {})
        weights = {}
        for family, config in self.budget.items():
            base = config.get("max_pct", 0.10)
            adj = adjustments.get(family, 1.0)
            weights[family] = base * adj

        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        return weights

    def check_diversity(self, allocated: Dict[str, List[str]]) -> Dict[str, float]:
        total = sum(len(v) for v in allocated.values())
        if total == 0:
            return {}

        diversity = {}
        for family, features in allocated.items():
            diversity[family] = len(features) / total

        max_family = max(diversity.items(), key=lambda x: x[1])
        if max_family[1] > 0.30:
            logger.warning(f"Alpha concentration risk: {max_family[0]} = {max_family[1]:.0%} (>30%)")

        return diversity
