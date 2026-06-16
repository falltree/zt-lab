import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("feature_selection", "trainhub")


class FeatureSelection:

    def __init__(
        self,
        min_ic: float = 0.003,
        min_ir: float = 0.1,
        min_stability: float = 0.5,
        max_drift: float = 0.5,
        max_features: int = 300,
    ):
        self.min_ic = min_ic
        self.min_ir = min_ir
        self.min_stability = min_stability
        self.max_drift = max_drift
        self.max_features = max_features

    def select_pipeline(
        self,
        df: pl.DataFrame,
        ic_results: Dict[str, Dict],
        feature_groups: Optional[Dict[str, List[str]]] = None,
        return_col: str = "future_return",
    ) -> Tuple[List[str], Dict]:
        audit = {
            "step1_hard_filter": 0,
            "step2_stability_filter": 0,
            "step3_drift_filter": 0,
            "final_count": 0,
        }

        logger.info("=" * 60)
        logger.info("Feature Selection Pipeline (Soft Constraint)")
        logger.info("=" * 60)

        all_candidates = list(ic_results.keys())
        logger.info(f"\n[Step 1] Hard filter (IC>={self.min_ic}, IR>={self.min_ir})...")
        selected = self._hard_filter(all_candidates, ic_results)
        audit["step1_hard_filter"] = len(selected)
        logger.info(f"  Hard filter: {len(all_candidates)} → {len(selected)}")

        if not selected:
            return selected, audit

        logger.info(f"\n[Step 2] Stability filter (consistency>={self.min_stability})...")
        stability_map = self._compute_stability_batch(df, selected, return_col)
        selected = [f for f in selected if stability_map.get(f, 0) >= self.min_stability]
        audit["step2_stability_filter"] = len(selected)
        logger.info(f"  Stability filter: → {len(selected)}")

        if not selected:
            return selected, audit

        logger.info(f"\n[Step 3] Drift filter (drift<={self.max_drift})...")
        drift_map = self._compute_drift_batch(df, selected)
        selected = [f for f in selected if drift_map.get(f, 0) <= self.max_drift]
        audit["step3_drift_filter"] = len(selected)
        logger.info(f"  Drift filter: → {len(selected)}")

        if len(selected) > self.max_features:
            selected = sorted(
                selected,
                key=lambda f: abs(ic_results.get(f, {}).get("ic_mean", 0)) * abs(ic_results.get(f, {}).get("ic_ir", 0)),
                reverse=True,
            )[:self.max_features]

        audit["final_count"] = len(selected)
        logger.info(f"\nFinal selected: {len(selected)} features (NO hard corr pruning)")
        logger.info("=" * 60)

        return selected, audit

    def _hard_filter(self, features: List[str], ic_results: Dict[str, Dict]) -> List[str]:
        selected = []
        for feat in features:
            stats = ic_results.get(feat, {})
            ic_mean = abs(stats.get("ic_mean", 0))
            ic_ir = abs(stats.get("ic_ir", 0))
            n_days = stats.get("n_days", 0)

            if n_days < 10:
                continue

            if ic_mean < self.min_ic:
                continue

            if ic_ir < self.min_ir:
                continue

            selected.append(feat)

        return selected

    def _compute_stability_batch(
        self,
        df: pl.DataFrame,
        features: List[str],
        return_col: str,
        n_splits: int = 4,
    ) -> Dict[str, float]:
        if return_col not in df.columns:
            return {f: 1.0 for f in features}

        dates = df["date"].unique().sort().to_list()
        n_dates = len(dates)
        if n_dates < n_splits * 10:
            return {f: 1.0 for f in features}

        split_size = n_dates // n_splits
        split_dfs = []
        for i in range(n_splits):
            start_idx = i * split_size
            end_idx = (i + 1) * split_size if i < n_splits - 1 else n_dates
            split_dates = set(dates[start_idx:end_idx])
            split_dfs.append(df.filter(pl.col("date").is_in(split_dates)))

        ret_ranks = []
        for sdf in split_dfs:
            ret_ranks.append(
                sdf.select(pl.col(return_col).rank(method="average").over("date").alias("rr")).to_numpy().flatten()
            )

        stability_map = {}
        for feat in features:
            if feat not in df.columns:
                stability_map[feat] = 0.0
                continue

            ics = []
            for i, sdf in enumerate(split_dfs):
                if len(sdf) < 30:
                    continue
                fr = sdf.select(pl.col(feat).rank(method="average").over("date")).to_numpy().flatten()
                rr = ret_ranks[i]
                mask = ~(np.isnan(fr) | np.isnan(rr))
                if mask.sum() < 30:
                    continue
                corr = np.corrcoef(fr[mask], rr[mask])[0, 1]
                if not np.isnan(corr):
                    ics.append(corr)

            if len(ics) < 2:
                stability_map[feat] = 0.0
                continue

            mean_ic = np.mean(ics)
            same_sign = sum(1 for ic in ics if np.sign(ic) == np.sign(mean_ic))
            stability_map[feat] = same_sign / len(ics)

        return stability_map

    def _compute_drift_batch(self, df: pl.DataFrame, features: List[str]) -> Dict[str, float]:
        if "date" not in df.columns:
            return {f: 0.0 for f in features}

        dates = df["date"].unique().sort().to_list()
        n_dates = len(dates)
        if n_dates < 40:
            return {f: 0.0 for f in features}

        half = n_dates // 2
        first_half = set(dates[:half])
        second_half = set(dates[half:])

        df1 = df.filter(pl.col("date").is_in(first_half))
        df2 = df.filter(pl.col("date").is_in(second_half))

        drift_map = {}
        for feat in features:
            if feat not in df.columns:
                drift_map[feat] = 1.0
                continue

            mean1 = df1[feat].drop_nulls().mean()
            std1 = df1[feat].drop_nulls().std()
            mean2 = df2[feat].drop_nulls().mean()

            if std1 is None or std1 < 1e-10 or mean1 is None or mean2 is None:
                drift_map[feat] = 0.0
                continue

            drift_map[feat] = abs(float(mean2 - mean1) / float(std1))

        return drift_map

    def select_by_ic(
        self,
        ic_results: Dict[str, Dict],
        feature_groups: Optional[Dict[str, List[str]]] = None,
    ) -> List[str]:
        scored = []
        for feat, stats in ic_results.items():
            ic_mean = stats.get("ic_mean", 0.0)
            ic_ir = stats.get("ic_ir", 0.0)
            n_days = stats.get("n_days", 0)

            if n_days < 10:
                continue
            if abs(ic_mean) < self.min_ic:
                continue
            if abs(ic_ir) < self.min_ir:
                continue

            score = abs(ic_mean) * abs(ic_ir)
            scored.append((feat, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [s[0] for s in scored[:self.max_features]]

    def select_top_n_by_abs_ic(
        self,
        ic_results: Dict[str, Dict],
        n: int = 100,
    ) -> List[str]:
        scored = []
        for feat, stats in ic_results.items():
            ic_mean = stats.get("ic_mean", 0.0)
            n_days = stats.get("n_days", 0)
            if n_days < 10:
                continue
            scored.append((feat, abs(ic_mean)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [s[0] for s in scored[:n]]
