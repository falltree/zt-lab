import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("feature_survival", "trainhub")


class FeatureSurvival:

    def __init__(
        self,
        min_monthly_positive_rate: float = 0.5,
        min_half_life_months: int = 12,
        min_regime_consistency: float = 0.4,
        min_rolling_ir: float = 0.2,
        max_ic_correlation: float = 0.95,
    ):
        self.min_monthly_positive_rate = min_monthly_positive_rate
        self.min_half_life_months = min_half_life_months
        self.min_regime_consistency = min_regime_consistency
        self.min_rolling_ir = min_rolling_ir
        self.max_ic_correlation = max_ic_correlation

    def analyze(
        self,
        daily_ic: pl.DataFrame,
        regime_map: Optional[pl.DataFrame] = None,
        feature_cols: Optional[List[str]] = None,
    ) -> pl.DataFrame:
        if daily_ic is None or daily_ic.is_empty():
            logger.error("No daily IC data provided")
            return pl.DataFrame()

        if feature_cols is None:
            available_features = daily_ic["feature"].unique().to_list()
            feature_cols = [f for f in available_features if f != "regime"]

        logger.info(f"Feature Survival Analysis: {len(feature_cols)} features")

        ic_pivot = self._pivot_ic(daily_ic, feature_cols)
        if ic_pivot.is_empty():
            return pl.DataFrame()

        results = []
        for feat in feature_cols:
            if feat not in ic_pivot.columns:
                continue
            survival = self._analyze_single(ic_pivot, feat, daily_ic, regime_map)
            survival["feature"] = feat
            results.append(survival)

        if not results:
            return pl.DataFrame()

        result_df = pl.DataFrame(results)
        result_df = self._classify_survival(result_df)
        result_df = self._assign_family(result_df)
        self._log_summary(result_df)
        return result_df

    def select_by_information_increment(
        self,
        survival_df: pl.DataFrame,
        budget: int = 30,
        max_per_family: int = 3,
        min_score: float = 0.10,
    ) -> List[str]:
        if survival_df.is_empty():
            return []

        sorted_df = survival_df.sort("survival_score", descending=True)

        family_count: Dict[str, int] = {}
        selected = []

        for row in sorted_df.iter_rows(named=True):
            family = row.get("family", "other")
            if family_count.get(family, 0) >= max_per_family:
                continue

            score = row.get("survival_score", 0)
            if score < min_score:
                continue

            selected.append(row["feature"])
            family_count[family] = family_count.get(family, 0) + 1

            if len(selected) >= budget:
                break

        logger.info(f"Information-increment selection: {len(selected)}/{budget}")
        for family, count in sorted(family_count.items(), key=lambda x: -x[1]):
            logger.info(f"  {family}: {count}")

        return selected

    @staticmethod
    def deduplicate_by_ic_correlation(
        survival_df_or_none,
        daily_ic: pl.DataFrame,
        max_corr: float = 0.95,
    ) -> List[str]:
        # Support both instance method and static call
        if survival_df_or_none is None or not hasattr(survival_df_or_none, 'is_empty'):
            # Called as static: survival_df_or_none is actually daily_ic
            # Shift args: (None, survival_df, daily_ic, max_corr)
            return []

        survival_df = survival_df_or_none
        if survival_df.is_empty():
            return []

        sorted_df = survival_df.sort("survival_score", descending=True)
        features = sorted_df["feature"].to_list()
        if len(features) <= 1:
            return features

        # Build IC pivot from daily_ic
        available_features = daily_ic["feature"].unique().to_list()
        valid_features = [f for f in features if f in available_features]
        if not valid_features:
            return features

        filtered = daily_ic.filter(pl.col("feature").is_in(valid_features))
        if filtered.is_empty():
            return features

        ic_pivot = filtered.pivot(on="feature", index="date", values="ic").sort("date")
        if ic_pivot.is_empty():
            return features

        selected = []
        selected_cols = []

        for feat in features:
            if feat not in ic_pivot.columns:
                continue

            ic_series = ic_pivot[feat].drop_nulls().to_numpy()
            if len(ic_series) < 20:
                continue

            is_redundant = False
            for sel_feat, sel_ic in selected_cols:
                if len(ic_series) != len(sel_ic):
                    continue
                mask = ~(np.isnan(ic_series) | np.isnan(sel_ic))
                if mask.sum() < 20:
                    continue
                corr = np.corrcoef(ic_series[mask], sel_ic[mask])[0, 1]
                if not np.isnan(corr) and abs(corr) > max_corr:
                    is_redundant = True
                    break

            if not is_redundant:
                selected.append(feat)
                selected_cols.append((feat, ic_series))

        removed = len(features) - len(selected)
        logger.info(f"IC correlation dedup: {len(features)} → {len(selected)} (removed {removed} redundant)")
        return selected

    # ================================================================
    # Internal methods
    # ================================================================

    def _pivot_ic(self, daily_ic: pl.DataFrame, feature_cols: List[str]) -> pl.DataFrame:
        available_features = daily_ic["feature"].unique().to_list()
        valid_features = [f for f in feature_cols if f in available_features]
        if not valid_features:
            return pl.DataFrame()

        filtered = daily_ic.filter(pl.col("feature").is_in(valid_features))
        if filtered.is_empty():
            return pl.DataFrame()

        pivot = filtered.pivot(on="feature", index="date", values="ic")
        return pivot.sort("date")

    def _analyze_single(
        self,
        ic_pivot: pl.DataFrame,
        feat: str,
        daily_ic: pl.DataFrame,
        regime_map: Optional[pl.DataFrame],
    ) -> Dict:
        ic_series = ic_pivot[feat].drop_nulls().to_numpy()
        n_days = len(ic_series)
        result = {}

        result["ic_mean"] = float(np.mean(ic_series)) if n_days > 0 else 0.0
        result["ic_std"] = float(np.std(ic_series)) if n_days > 0 else 0.0
        result["ic_ir"] = result["ic_mean"] / (result["ic_std"] + 1e-10)
        result["n_days"] = n_days
        result["pos_rate"] = float(np.mean(ic_series > 0)) if n_days > 0 else 0.0

        monthly_pos = self._compute_monthly_positive_rate(ic_series, ic_pivot)
        result["monthly_positive_rate"] = monthly_pos

        rolling_ir = self._compute_rolling_ir(ic_series)
        result["rolling_ir"] = rolling_ir

        half_life = self._compute_half_life(ic_series)
        result["half_life_months"] = half_life

        ic_decay = self._compute_ic_decay(ic_series)
        result["ic_decay_ratio"] = ic_decay

        regime_cons = self._compute_regime_consistency(feat, daily_ic, regime_map)
        result["regime_consistency"] = regime_cons

        turnover_stab = self._compute_turnover_stability(ic_series)
        result["turnover_stability"] = turnover_stab

        result["survival_score"] = self._compute_survival_score(result)

        return result

    def _compute_monthly_positive_rate(self, ic_series: np.ndarray, ic_pivot: pl.DataFrame) -> float:
        n = len(ic_series)
        if n < 40:
            return 0.0

        dates = ic_pivot["date"].to_list()[:n]
        try:
            ym = [str(d)[:7] for d in dates]
        except Exception:
            return 0.0

        unique_ym = sorted(set(ym))
        if len(unique_ym) < 6:
            return 0.0

        monthly_ics = []
        for y in unique_ym:
            mask = [i for i, y_val in enumerate(ym) if y_val == y]
            if len(mask) >= 5:
                monthly_ics.append(np.mean(ic_series[mask]))

        if not monthly_ics:
            return 0.0

        overall_sign = np.sign(np.mean(ic_series))
        positive = sum(1 for mic in monthly_ics if np.sign(mic) == overall_sign)
        return positive / len(monthly_ics)

    def _compute_rolling_ir(self, ic_series: np.ndarray, window: int = 60) -> float:
        n = len(ic_series)
        if n < window * 2:
            return abs(np.mean(ic_series)) / (np.std(ic_series) + 1e-10) if n > 0 else 0.0

        rolling_means = []
        rolling_stds = []
        for i in range(window, n, window // 2):
            chunk = ic_series[max(0, i - window):i]
            rolling_means.append(np.mean(chunk))
            rolling_stds.append(np.std(chunk))

        if not rolling_means:
            return 0.0

        mean_of_means = np.mean(rolling_means)
        std_of_means = np.std(rolling_means)
        if std_of_means < 1e-10:
            return abs(mean_of_means) / 1e-10

        return abs(mean_of_means) / std_of_means

    def _compute_half_life(self, ic_series: np.ndarray) -> float:
        n = len(ic_series)
        if n < 60:
            return 0.0

        abs_ic = np.abs(ic_series)
        n_months = n // 21
        if n_months < 6:
            return 0.0

        monthly_abs_ic = []
        for i in range(n_months):
            start = i * 21
            end = min((i + 1) * 21, n)
            monthly_abs_ic.append(np.mean(abs_ic[start:end]))

        if len(monthly_abs_ic) < 4:
            return 0.0

        first_half = np.mean(monthly_abs_ic[:len(monthly_abs_ic) // 2])
        second_half = np.mean(monthly_abs_ic[len(monthly_abs_ic) // 2:])

        if first_half <= 1e-10:
            return 0.0

        decay_rate = second_half / first_half
        if decay_rate >= 1.0:
            return float(n_months)
        if decay_rate <= 0.0:
            return 0.0

        half_life = -len(monthly_abs_ic) / (2.0 * np.log(decay_rate + 1e-10))
        return max(0.0, min(half_life, float(n_months)))

    def _compute_ic_decay(self, ic_series: np.ndarray) -> float:
        n = len(ic_series)
        if n < 60:
            return 0.0

        n_buckets = min(6, n // 30)
        if n_buckets < 2:
            return 0.0

        bucket_size = n // n_buckets
        first_ic = np.mean(ic_series[:bucket_size])
        last_ic = np.mean(ic_series[-bucket_size:])

        if abs(first_ic) < 1e-10:
            return 0.0

        return last_ic / first_ic

    def _compute_regime_consistency(
        self, feat: str, daily_ic: pl.DataFrame, regime_map: Optional[pl.DataFrame]
    ) -> float:
        if regime_map is None or regime_map.is_empty():
            return 0.5
        if "regime_trend" not in daily_ic.columns:
            return 0.5

        feat_ic = daily_ic.filter(pl.col("feature") == feat)
        if feat_ic.is_empty():
            return 0.5

        feat_with_regime = feat_ic.join(regime_map, on="date", how="left")
        if feat_with_regime.is_empty() or "regime_trend" not in feat_with_regime.columns:
            return 0.5

        regime_ics = {}
        for regime_val in feat_with_regime["regime_trend"].drop_nulls().unique().to_list():
            subset = feat_with_regime.filter(pl.col("regime_trend") == regime_val)
            if len(subset) >= 10:
                regime_ics[regime_val] = subset["ic"].mean()

        if len(regime_ics) < 2:
            return 0.5

        overall_sign = np.sign(np.mean(list(regime_ics.values())))
        consistent = sum(1 for v in regime_ics.values() if np.sign(v) == overall_sign)
        return consistent / len(regime_ics)

    def _compute_turnover_stability(self, ic_series: np.ndarray) -> float:
        n = len(ic_series)
        if n < 40:
            return 0.0

        window = min(20, n // 4)
        rolling_ic = np.convolve(ic_series, np.ones(window) / window, mode='valid')
        if len(rolling_ic) < 2:
            return 0.0

        sign_changes = np.sum(np.diff(np.sign(rolling_ic)) != 0)
        max_changes = len(rolling_ic) - 1
        return 1.0 - (sign_changes / max_changes)

    def _compute_survival_score(self, metrics: Dict) -> float:
        score = 0.0

        abs_ic = abs(metrics.get("ic_mean", 0))
        score += min(abs_ic / 0.03, 1.0) * 0.10

        monthly_pos = metrics.get("monthly_positive_rate", 0)
        score += monthly_pos * 0.25

        rolling_ir = abs(metrics.get("rolling_ir", 0))
        score += min(rolling_ir / 0.5, 1.0) * 0.15

        half_life = metrics.get("half_life_months", 0)
        if half_life >= 24:
            hl_score = 1.0
        elif half_life >= 12:
            hl_score = 0.8
        elif half_life >= 6:
            hl_score = 0.5
        else:
            hl_score = max(0, half_life / 6) * 0.3
        score += hl_score * 0.15

        regime_cons = metrics.get("regime_consistency", 0.5)
        score += regime_cons * 0.15

        turnover_stab = metrics.get("turnover_stability", 0)
        score += turnover_stab * 0.10

        decay = metrics.get("ic_decay_ratio", 0)
        if decay > 0.5:
            decay_score = min(decay, 1.5) / 1.5
        else:
            decay_score = max(0, decay / 0.5) * 0.3
        score += decay_score * 0.10

        return round(score, 4)

    def _classify_survival(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.with_columns(
            pl.when(pl.col("survival_score") >= 0.65)
            .then(pl.lit("strong"))
            .when(pl.col("survival_score") >= 0.45)
            .then(pl.lit("moderate"))
            .when(pl.col("survival_score") >= 0.30)
            .then(pl.lit("weak"))
            .otherwise(pl.lit("dead"))
            .alias("survival_class")
        )
        return df

    def _assign_family(self, df: pl.DataFrame) -> pl.DataFrame:
        from trainer.features.feature_groups import FeatureGroups
        fg = FeatureGroups()
        families = []
        for feat in df["feature"].to_list():
            families.append(fg._classify_feature(feat))
        df = df.with_columns(pl.Series("family", families))
        return df

    def _log_summary(self, df: pl.DataFrame):
        if df.is_empty():
            return

        total = len(df)
        class_counts = df.group_by("survival_class").agg(pl.len().alias("n")).sort("n", descending=True)

        logger.info(f"\n  Feature Survival Summary ({total} features):")
        for row in class_counts.iter_rows(named=True):
            pct = row["n"] / total * 100
            logger.info(f"    {row['survival_class']:>10s}: {row['n']:3d} ({pct:5.1f}%)")

        family_summary = (
            df.group_by("family")
            .agg([
                pl.len().alias("total"),
                pl.col("survival_score").mean().alias("avg_score"),
                (pl.col("survival_class") == "strong").sum().alias("n_strong"),
            ])
            .sort("avg_score", descending=True)
        )
        logger.info(f"\n  Family Survival Summary:")
        for row in family_summary.iter_rows(named=True):
            logger.info(
                f"    {row['family']:<20} total={row['total']:3d}  "
                f"avg_score={row['avg_score']:.3f}  strong={row['n_strong']}"
            )

        strong = df.filter(pl.col("survival_class") == "strong").sort("survival_score", descending=True)
        if not strong.is_empty():
            logger.info(f"\n  Top Surviving Features:")
            for row in strong.head(20).iter_rows(named=True):
                logger.info(
                    f"    {row['feature']:<35} score={row['survival_score']:.3f}  "
                    f"monthly_pos={row['monthly_positive_rate']:.2f}  "
                    f"rolling_ir={row['rolling_ir']:.2f}  "
                    f"hl={row['half_life_months']:.0f}m  "
                    f"regime_cons={row['regime_consistency']:.2f}  "
                    f"ic={row['ic_mean']:.4f}"
                )

    def filter_production_ready(
        self,
        survival_df: pl.DataFrame,
        min_score: float = 0.30,
    ) -> List[str]:
        if survival_df.is_empty():
            return []

        # Relaxed filter: only require min_score, not additional constraints
        # The layered selection will handle per-layer quality control
        ready = survival_df.filter(
            (pl.col("survival_score") >= min_score)
        )

        features = ready["feature"].to_list()
        logger.info(f"  Production-ready features: {len(features)}/{len(survival_df)}")
        return features
