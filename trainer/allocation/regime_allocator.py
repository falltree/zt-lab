import numpy as np
from typing import Dict, List, Optional
from core.logger import Logger
from trainer.allocation.alpha_budget import AlphaBudget

logger = Logger.get_logger("regime_allocator", "trainhub")


class RegimeAllocator:

    def __init__(self, base_budget: int = 50):
        self.base_budget = base_budget

    def compute_regime_weights(
        self,
        ic_results: Dict[str, Dict],
        regime_ic: Dict[str, Dict[str, Dict]],
        family_features: Dict[str, List[str]],
    ) -> Dict[str, Dict[str, float]]:
        regime_family_weights = {}

        for regime_name, regime_ic_results in regime_ic.items():
            family_ic_sum = {}
            for family, features in family_features.items():
                total_ic = 0
                count = 0
                for feat in features:
                    stats = regime_ic_results.get(feat, {})
                    ic = abs(stats.get("ic_mean", 0))
                    if stats.get("n_days", 0) > 0:
                        total_ic += ic
                        count += 1
                if count > 0:
                    family_ic_sum[family] = total_ic / count

            total = sum(family_ic_sum.values())
            if total > 0:
                weights = {k: v / total for k, v in family_ic_sum.items()}
            else:
                n = len(family_ic_sum)
                weights = {k: 1.0 / n for k in family_ic_sum}

            regime_family_weights[regime_name] = weights

        return regime_family_weights

    def select_regime_features(
        self,
        family_features: Dict[str, List[str]],
        regime_ic: Dict[str, Dict[str, Dict]],
        per_regime_budget: int = 30,
    ) -> Dict[str, List[str]]:
        regime_features = {}

        for regime_name, regime_ic_results in regime_ic.items():
            all_scored = []
            for family, features in family_features.items():
                for feat in features:
                    stats = regime_ic_results.get(feat, {})
                    ic_mean = abs(stats.get("ic_mean", 0))
                    ic_ir = abs(stats.get("ic_ir", 0))
                    n_days = stats.get("n_days", 0)
                    if n_days < 10 or ic_mean < 0.003:
                        continue
                    score = ic_mean * ic_ir
                    all_scored.append((feat, score, family))

            all_scored.sort(key=lambda x: x[1], reverse=True)

            budget = AlphaBudget(total_budget=per_regime_budget)
            family_allocated = budget.allocate(family_features, regime_ic_results)

            selected = []
            for features in family_allocated.values():
                selected.extend(features)

            regime_features[regime_name] = selected
            logger.info(f"  Regime '{regime_name}': {len(selected)} features")

        return regime_features

    def print_regime_comparison(
        self,
        regime_family_weights: Dict[str, Dict[str, float]],
    ):
        all_families = set()
        for weights in regime_family_weights.values():
            all_families.update(weights.keys())

        print("\n" + "=" * 80)
        print("Regime-Specific Feature Family Weights")
        print("=" * 80)

        header = f"{'Family':<20}"
        for rn in regime_family_weights.keys():
            header += f" {rn:>12}"
        print(header)
        print("-" * 80)

        for family in sorted(all_families):
            row = f"{family:<20}"
            for rn in regime_family_weights:
                w = regime_family_weights[rn].get(family, 0)
                row += f" {w:>11.1%}"
            print(row)

        print("=" * 80)
