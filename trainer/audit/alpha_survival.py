import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger

logger = Logger.get_logger("alpha_survival", "trainhub")


class AlphaSurvival:

    def __init__(self, n_buckets: int = 6, min_half_life: int = 20,
                 min_monthly_stability: float = 0.5, min_regime_consistency: float = 0.4):
        self.n_buckets = n_buckets
        self.min_half_life = min_half_life
        self.min_monthly_stability = min_monthly_stability
        self.min_regime_consistency = min_regime_consistency

    def analyze(self, daily_ic: pl.DataFrame, regime_map: Optional[pl.DataFrame] = None,
                feature_cols: Optional[List[str]] = None) -> pl.DataFrame:
        if daily_ic is None or daily_ic.is_empty():
            logger.error("No daily IC data provided")
            return pl.DataFrame()

        if feature_cols is None:
            feature_cols = [c for c in daily_ic.columns if c not in ("date",)]
            if "regime" in feature_cols:
                feature_cols.remove("regime")

        logger.info(f"Alpha Survival Analysis: {len(feature_cols)} features")

        ic_pivot = self._pivot_ic(daily_ic, feature_cols)
        if ic_pivot.is_empty():
            return pl.DataFrame()

        results = []
        for feat in feature_cols:
            if feat not in ic_pivot.columns:
                continue
            survival = self._analyze_single_feature(ic_pivot, feat, daily_ic, regime_map)
            survival["feature"] = feat
            results.append(survival)

        if not results:
            return pl.DataFrame()

        result_df = pl.DataFrame(results)

        result_df = self._classify_survival(result_df)

        self._log_summary(result_df)

        return result_df

    def _pivot_ic(self, daily_ic: pl.DataFrame, feature_cols: List[str]) -> pl.DataFrame:
        available_features = daily_ic["feature"].unique().to_list()
        if not available_features:
            return pl.DataFrame()

        pivot = daily_ic.pivot(
            on="feature",
            index="date",
            values="ic",
        )
        return pivot.sort("date")

    def _analyze_single_feature(self, ic_pivot: pl.DataFrame, feat: str,
                                 daily_ic: pl.DataFrame,
                                 regime_map: Optional[pl.DataFrame]) -> Dict:
        ic_series = ic_pivot[feat].drop_nulls().to_numpy()
        n_days = len(ic_series)

        result = {}

        result["ic_mean"] = float(np.mean(ic_series)) if n_days > 0 else 0.0
        result["ic_std"] = float(np.std(ic_series)) if n_days > 0 else 0.0
        result["ic_ir"] = result["ic_mean"] / (result["ic_std"] + 1e-10)
        result["n_days"] = n_days
        result["pos_rate"] = float(np.mean(ic_series > 0)) if n_days > 0 else 0.0

        half_life = self._compute_half_life(ic_series)
        result["half_life"] = half_life

        monthly_stability = self._compute_monthly_stability(ic_series, ic_pivot)
        result["monthly_stability"] = monthly_stability

        ic_decay_ratio = self._compute_ic_decay_ratio(ic_series)
        result["ic_decay_ratio"] = ic_decay_ratio

        regime_consistency = self._compute_regime_consistency(feat, daily_ic, regime_map)
        result["regime_consistency"] = regime_consistency

        turnover_stability = self._compute_turnover_stability(ic_series)
        result["turnover_stability"] = turnover_stability

        result["survival_score"] = self._compute_survival_score(result)

        return result

    def _compute_half_life(self, ic_series: np.ndarray) -> float:
        n = len(ic_series)
        if n < 40:
            return 0.0

        abs_ic = np.abs(ic_series)
        window = min(252, n)

        first_half = abs_ic[:window // 2].mean()
        second_half = abs_ic[window // 2:window].mean()

        if first_half <= 1e-10:
            return 0.0

        decay_rate = second_half / first_half

        if decay_rate >= 1.0:
            return float(n)

        if decay_rate <= 0.0:
            return 0.0

        half_life = -window / (2.0 * np.log(decay_rate + 1e-10))
        return max(0.0, min(float(half_life), float(n)))

    def _compute_monthly_stability(self, ic_series: np.ndarray,
                                    ic_pivot: pl.DataFrame) -> float:
        n = len(ic_series)
        if n < 40:
            return 0.0

        bucket_size = max(1, n // self.n_buckets)
        bucket_ics = []
        for i in range(self.n_buckets):
            start = i * bucket_size
            end = min((i + 1) * bucket_size, n)
            if start >= n:
                break
            bucket_mean = np.mean(ic_series[start:end])
            bucket_ics.append(bucket_mean)

        if len(bucket_ics) < 2:
            return 0.0

        overall_sign = np.sign(np.mean(ic_series))
        consistent = sum(1 for bic in bucket_ics if np.sign(bic) == overall_sign)
        return consistent / len(bucket_ics)

    def _compute_ic_decay_ratio(self, ic_series: np.ndarray) -> float:
        n = len(ic_series)
        if n < 40:
            return 0.0

        n_buckets = min(self.n_buckets, n // 10)
        if n_buckets < 2:
            return 0.0

        bucket_size = n // n_buckets
        first_ic = np.mean(ic_series[:bucket_size])
        last_ic = np.mean(ic_series[-bucket_size:])

        if abs(first_ic) < 1e-10:
            return 0.0

        return last_ic / first_ic

    def _compute_regime_consistency(self, feat: str, daily_ic: pl.DataFrame,
                                     regime_map: Optional[pl.DataFrame]) -> float:
        if regime_map is None or regime_map.is_empty():
            return 0.5

        if "regime" not in daily_ic.columns:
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
        score += min(abs_ic / 0.03, 1.0) * 0.15

        abs_ir = abs(metrics.get("ic_ir", 0))
        score += min(abs_ir / 0.3, 1.0) * 0.10

        half_life = metrics.get("half_life", 0)
        if half_life >= 252:
            hl_score = 1.0
        elif half_life >= 126:
            hl_score = 0.8
        elif half_life >= 60:
            hl_score = 0.6
        elif half_life >= 20:
            hl_score = 0.4
        else:
            hl_score = max(0, half_life / 20) * 0.2
        score += hl_score * 0.25

        monthly_stab = metrics.get("monthly_stability", 0)
        score += monthly_stab * 0.20

        regime_cons = metrics.get("regime_consistency", 0.5)
        score += regime_cons * 0.15

        turnover_stab = metrics.get("turnover_stability", 0)
        score += turnover_stab * 0.10

        decay = metrics.get("ic_decay_ratio", 0)
        if decay > 0.5:
            decay_score = min(decay, 1.5) / 1.5
        else:
            decay_score = max(0, decay / 0.5) * 0.3
        score += decay_score * 0.05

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

    def _log_summary(self, df: pl.DataFrame):
        if df.is_empty():
            return

        total = len(df)
        class_counts = df.group_by("survival_class").agg(pl.len().alias("n")).sort("n", descending=True)

        logger.info(f"\n  Alpha Survival Summary ({total} features):")
        for row in class_counts.iter_rows(named=True):
            pct = row["n"] / total * 100
            logger.info(f"    {row['survival_class']:>10s}: {row['n']:3d} ({pct:5.1f}%)")

        strong = df.filter(pl.col("survival_class") == "strong").sort("survival_score", descending=True)
        if not strong.is_empty():
            logger.info(f"\n  Top Surviving Alphas:")
            for row in strong.head(15).iter_rows(named=True):
                feat = row["feature"]
                score = row["survival_score"]
                hl = row["half_life"]
                ms = row["monthly_stability"]
                ic = row["ic_mean"]
                logger.info(f"    {feat:<30} score={score:.3f}  half_life={hl:>6.0f}  monthly_stab={ms:.2f}  ic={ic:>7.4f}")

    def filter_production_ready(self, survival_df: pl.DataFrame,
                                 min_survival_score: float = 0.45) -> List[str]:
        if survival_df.is_empty():
            return []

        ready = survival_df.filter(
            (pl.col("survival_score") >= min_survival_score) &
            (pl.col("half_life") >= self.min_half_life) &
            (pl.col("monthly_stability") >= self.min_monthly_stability) &
            (pl.col("regime_consistency") >= self.min_regime_consistency)
        )

        features = ready["feature"].to_list()
        logger.info(f"  Production-ready features: {len(features)}/{len(survival_df)}")
        return features

    def get_survival_report(self, survival_df: pl.DataFrame) -> str:
        if survival_df.is_empty():
            return "No survival data available"

        lines = []
        lines.append("=" * 80)
        lines.append("ALPHA SURVIVAL REPORT")
        lines.append("=" * 80)

        for cls in ["strong", "moderate", "weak", "dead"]:
            subset = survival_df.filter(pl.col("survival_class") == cls)
            if subset.is_empty():
                continue
            lines.append(f"\n{cls.upper()} ({len(subset)} features):")
            for row in subset.sort("survival_score", descending=True).head(10).iter_rows(named=True):
                lines.append(
                    f"  {row['feature']:<30} "
                    f"score={row['survival_score']:.3f} "
                    f"hl={row['half_life']:.0f} "
                    f"ms={row['monthly_stability']:.2f} "
                    f"rc={row['regime_consistency']:.2f} "
                    f"ic={row['ic_mean']:.4f}"
                )

        return "\n".join(lines)
