"""Alpha Behavior Analyzer.

Comprehensive behavioral profiling of alpha factors:
- Turnover: IC sign flip frequency
- Persistence: IC autocorrelation
- Non-linearity: |IC| vs rank quantile deviation
- Tail risk: IC distribution skewness and kurtosis
- Regime sensitivity: IC std across market regimes

Behavior type classification based on the above metrics.

All operations are vectorized using Polars. No per-stock loops.
"""

import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("alpha_behavior", "trainhub")


class AlphaBehaviorAnalyzer:
    """Analyze alpha behavior profiles from IC time series."""

    # Behavior type thresholds
    TURNOVER_STABLE = 0.3
    TURNOVER_NOISY = 0.5
    PERSISTENCE_POSITIVE = 0.3
    REGIME_SENSITIVE = 0.02
    TAIL_RISK_KURTOSIS = 3.0

    @classmethod
    def analyze(
        cls,
        ic_df: pl.DataFrame,
        features: Optional[List[str]] = None,
    ) -> Tuple[pl.DataFrame, Dict[str, Dict]]:
        """Comprehensive alpha behavior profiling.

        Args:
            ic_df: DataFrame with columns [date, feature, ic]
            features: optional feature list to analyze (default: all)

        Returns:
            Tuple of (behavior_df, behavior_profiles)
            behavior_df: [feature, turnover, persistence, non_linearity,
                          tail_risk, regime_sensitivity]
            behavior_profiles: {feature: {turnover, persistence, non_linearity,
                                           tail_risk, regime_sensitivity,
                                           behavior_type}}
        """
        if features is not None:
            ic_df = ic_df.filter(pl.col("feature").is_in(features))

        if ic_df.is_empty():
            logger.warning("AlphaBehavior: empty IC data")
            return pl.DataFrame(), {}

        # Sort by date within each feature for time-series metrics
        ic_df = ic_df.sort(["feature", "date"])

        # --- Vectorized computation of all behavior metrics ---
        behavior_df = cls._compute_metrics(ic_df)

        if behavior_df.is_empty():
            logger.warning("AlphaBehavior: no metrics computed")
            return pl.DataFrame(), {}

        # --- Classify behavior type ---
        behavior_df = behavior_df.with_columns(
            cls._classify_behavior(behavior_df).alias("behavior_type")
        )

        # --- Build per-feature profiles ---
        behavior_profiles = cls._build_profiles(behavior_df)

        # Summary log
        type_counts: Dict[str, int] = {}
        for profile in behavior_profiles.values():
            bt = profile["behavior_type"]
            type_counts[bt] = type_counts.get(bt, 0) + 1
        summary = ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
        logger.info(f"  Alpha Behavior: {len(behavior_profiles)} features profiled → {summary}")

        return behavior_df, behavior_profiles

    # ------------------------------------------------------------------
    # Metric computation (vectorized)
    # ------------------------------------------------------------------

    @classmethod
    def _compute_metrics(cls, ic_df: pl.DataFrame) -> pl.DataFrame:
        """Compute all behavior metrics vectorized per feature.

        Metrics:
        1. turnover: IC sign flip frequency
        2. persistence: IC autocorrelation (lag-1)
        3. non_linearity: |IC| vs rank quantile deviation
        4. tail_risk: kurtosis of IC distribution
        5. regime_sensitivity: std of IC across regimes (approximated via
           rolling window segmentation)
        """
        # Pivot to wide form: date × feature
        ic_pivot = ic_df.pivot(on="feature", index="date", values="ic")
        feature_cols = [c for c in ic_pivot.columns if c != "date"]

        if not feature_cols:
            return pl.DataFrame()

        # --- 1. Turnover: IC sign flip frequency ---
        turnover_exprs = []
        for feat in feature_cols:
            sign = pl.col(feat).sign()
            sign_change = (sign != sign.shift(1)).cast(pl.Int32)
            n_flips = sign_change.sum() - 1  # first row always "changes" from null
            n_total = pl.col(feat).count()
            turnover_exprs.append(
                pl.when(n_total > 1)
                .then((n_flips - pl.lit(1)) / (n_total - pl.lit(1)))
                .otherwise(pl.lit(0.0))
                .alias(feat)
            )

        # Build turnover from long-form grouped (more reliable for varying lengths)
        turnover_rows = []
        persistence_rows = []
        nonlinearity_rows = []
        tail_risk_rows = []
        regime_sensitivity_rows = []

        for feat in feature_cols:
            feat_ic = (
                ic_df
                .filter(pl.col("feature") == feat)
                .sort("date")
                .select("ic")
                .to_numpy()
                .flatten()
            )

            n = len(feat_ic)
            if n < 3:
                turnover_rows.append(0.0)
                persistence_rows.append(0.0)
                nonlinearity_rows.append(0.0)
                tail_risk_rows.append(0.0)
                regime_sensitivity_rows.append(0.0)
                continue

            # 1. Turnover
            signs = np.sign(feat_ic)
            sign_flips = np.sum(signs[1:] != signs[:-1])
            turnover = sign_flips / (n - 1)
            turnover_rows.append(float(turnover))

            # 2. Persistence: lag-1 autocorrelation
            ic_t = feat_ic[1:]
            ic_t1 = feat_ic[:-1]
            if np.std(ic_t) < 1e-10 or np.std(ic_t1) < 1e-10:
                persistence = 0.0
            else:
                persistence = float(np.corrcoef(ic_t, ic_t1)[0, 1])
            persistence_rows.append(persistence)

            # 3. Non-linearity: |IC| vs rank quantile deviation
            abs_ic = np.abs(feat_ic)
            ranks = np.argsort(np.argsort(abs_ic)) / max(n - 1, 1)
            # Normalize both to [0, 1]
            abs_ic_norm = (abs_ic - abs_ic.min()) / max(abs_ic.max() - abs_ic.min(), 1e-10)
            deviation = np.mean(np.abs(abs_ic_norm - ranks))
            nonlinearity_rows.append(float(deviation))

            # 4. Tail risk: kurtosis of IC distribution
            # Excess kurtosis: E[(X-mu)^4] / sigma^4 - 3
            mean_ic = np.mean(feat_ic)
            std_ic = np.std(feat_ic)
            if std_ic < 1e-10:
                kurtosis = 0.0
            else:
                fourth_moment = np.mean((feat_ic - mean_ic) ** 4)
                kurtosis = float(fourth_moment / (std_ic ** 4))
            tail_risk_rows.append(kurtosis)

            # 5. Regime sensitivity: std of IC across time segments
            # Approximate regime by splitting into quarters
            n_segments = min(4, n // 20)  # at least 20 days per segment
            if n_segments < 2:
                regime_sensitivity_rows.append(0.0)
            else:
                segment_size = n // n_segments
                segment_means = []
                for s in range(n_segments):
                    start = s * segment_size
                    end = start + segment_size if s < n_segments - 1 else n
                    segment_means.append(np.mean(feat_ic[start:end]))
                regime_sensitivity = float(np.std(segment_means))
                regime_sensitivity_rows.append(regime_sensitivity)

        behavior_df = pl.DataFrame({
            "feature": feature_cols,
            "turnover": turnover_rows,
            "persistence": persistence_rows,
            "non_linearity": nonlinearity_rows,
            "tail_risk": tail_risk_rows,
            "regime_sensitivity": regime_sensitivity_rows,
        })

        return behavior_df

    # ------------------------------------------------------------------
    # Behavior classification
    # ------------------------------------------------------------------

    @classmethod
    def _classify_behavior(cls, df: pl.DataFrame) -> pl.Series:
        """Classify each feature into a behavior type.

        Priority order (first match wins):
        1. "stable_persistent": turnover < 0.3, persistence > 0.3
        2. "noisy_reversal": turnover > 0.5, persistence < 0
        3. "regime_dependent": regime_sensitivity > 0.02
        4. "tail_risky": tail_risk > 3.0 (kurtosis)
        5. "generic": default
        """
        return (
            pl.when(
                (pl.col("turnover") < cls.TURNOVER_STABLE) &
                (pl.col("persistence") > cls.PERSISTENCE_POSITIVE)
            )
            .then(pl.lit("stable_persistent"))
            .when(
                (pl.col("turnover") > cls.TURNOVER_NOISY) &
                (pl.col("persistence") < 0)
            )
            .then(pl.lit("noisy_reversal"))
            .when(pl.col("regime_sensitivity") > cls.REGIME_SENSITIVE)
            .then(pl.lit("regime_dependent"))
            .when(pl.col("tail_risk") > cls.TAIL_RISK_KURTOSIS)
            .then(pl.lit("tail_risky"))
            .otherwise(pl.lit("generic"))
        )

    # ------------------------------------------------------------------
    # Profile builder
    # ------------------------------------------------------------------

    @classmethod
    def _build_profiles(cls, behavior_df: pl.DataFrame) -> Dict[str, Dict]:
        """Build per-feature behavior profile dict."""
        profiles: Dict[str, Dict] = {}
        for row in behavior_df.iter_rows(named=True):
            feat = row["feature"]
            profiles[feat] = {
                "turnover": row["turnover"],
                "persistence": row["persistence"],
                "non_linearity": row["non_linearity"],
                "tail_risk": row["tail_risk"],
                "regime_sensitivity": row["regime_sensitivity"],
                "behavior_type": row["behavior_type"],
            }
        return profiles
