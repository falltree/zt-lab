import numpy as np
from typing import Dict, List, Optional, Tuple
from core.logger import Logger
from trainer.allocation.alpha_budget import AlphaBudget

logger = Logger.get_logger("family_allocator", "trainhub")


class FamilyAllocator:

    def __init__(
        self,
        total_budget: int = 150,
        custom_budget: Optional[Dict] = None,
    ):
        self.budget = AlphaBudget(total_budget=total_budget, custom_budget=custom_budget)

    def allocate(
        self,
        family_features: Dict[str, List[str]],
        ic_results: Dict[str, Dict],
    ) -> Tuple[List[str], Dict]:
        allocated = self.budget.allocate(family_features, ic_results)

        selected = []
        allocation_report = {}
        for family, features in allocated.items():
            selected.extend(features)
            if features:
                family_ics = []
                for feat in features:
                    stats = ic_results.get(feat, {})
                    ic = stats.get("ic_mean", 0)
                    # 只选择正IC特征
                    if ic <= 0:
                        continue
                    if stats.get("n_days", 0) > 0:
                        family_ics.append(ic)
                avg_ic = np.mean(family_ics) if family_ics else 0
                max_ic = max(family_ics) if family_ics else 0
                allocation_report[family] = {
                    "count": len(features),
                    "avg_ic": avg_ic,
                    "max_ic": max_ic,
                }

        diversity = self.budget.check_diversity(allocated)

        logger.info("\n" + "=" * 70)
        logger.info("Family Allocation Report")
        logger.info("=" * 70)
        logger.info(f"{'Family':<20} {'Count':>6} {'AvgIC':>8} {'MaxIC':>8} {'Share':>7}")
        logger.info("-" * 70)
        for family, report in sorted(allocation_report.items(), key=lambda x: x[1]["max_ic"], reverse=True):
            share = diversity.get(family, 0)
            logger.info(f"{family:<20} {report['count']:>6} {report['avg_ic']:>8.4f} {report['max_ic']:>8.4f} {share:>6.0%}")
        logger.info("=" * 70)

        return selected, allocation_report

    def allocate_regime_specific(
        self,
        family_features: Dict[str, List[str]],
        ic_results: Dict[str, Dict],
        regime_ic: Dict[str, Dict[str, Dict]],
    ) -> Dict[str, List[str]]:
        regime_allocated = {}

        for regime_name, regime_ic_results in regime_ic.items():
            regime_weights = self.budget.get_regime_weights(regime_name)

            regime_budget = AlphaBudget(
                total_budget=self.budget.total_budget,
                custom_budget={
                    family: {
                        "max_pct": regime_weights.get(family, config.get("max_pct", 0.05)),
                        "min_features": config.get("min_features", 0),
                        "max_features": config.get("max_features", 5),
                    }
                    for family, config in self.budget.budget.items()
                },
            )

            allocated = regime_budget.allocate(family_features, regime_ic_results)
            regime_allocated[regime_name] = []
            for features in allocated.values():
                regime_allocated[regime_name].extend(features)

            logger.info(f"  Regime '{regime_name}': {len(regime_allocated[regime_name])} features")

        return regime_allocated

    def get_conditional_importance(
        self,
        family_features: Dict[str, List[str]],
        ic_results: Dict[str, Dict],
        regime_ic: Dict[str, Dict[str, Dict]],
        top_n: int = 15,
    ) -> None:
        all_features = []
        for features in family_features.values():
            all_features.extend(features)

        feature_global_ic = {}
        for feat in all_features:
            stats = ic_results.get(feat, {})
            ic = stats.get("ic_mean", 0)
            # 只选择正IC特征
            if ic <= 0 or stats.get("n_days", 0) <= 0:
                continue
            feature_global_ic[feat] = ic

        top_features = sorted(feature_global_ic.items(), key=lambda x: x[1], reverse=True)[:top_n]
        regime_names = list(regime_ic.keys())

        header = f"{'Feature':<35} {'Family':<15}"
        for rn in regime_names:
            header += f" {rn:>10}"
        header += f" {'Global':>10}"

        print("\n" + "=" * (50 + 12 * (len(regime_names) + 1)))
        print("Conditional Feature Importance (Regime-Aware)")
        print("=" * (50 + 12 * (len(regime_names) + 1)))
        print(header)
        print("-" * (50 + 12 * (len(regime_names) + 1)))

        for feat, _ in top_features:
            family = self._find_family(feat, family_features)
            row = f"{feat:<35} {family:<15}"
            for rn in regime_names:
                regime_stats = regime_ic.get(rn, {}).get(feat, {})
                ic = regime_stats.get("ic_mean", 0)
                row += f" {ic:>10.4f}"
            global_ic = ic_results.get(feat, {}).get("ic_mean", 0)
            row += f" {global_ic:>10.4f}"
            print(row)

        print("=" * (50 + 12 * (len(regime_names) + 1)))

    @staticmethod
    def _find_family(feature: str, family_features: Dict[str, List[str]]) -> str:
        for family, features in family_features.items():
            if feature in features:
                return family
        return "unknown"
