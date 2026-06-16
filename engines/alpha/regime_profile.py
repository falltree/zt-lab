"""Alpha Regime Profiler.

Maps each alpha to the market regimes where it is most (and least)
effective.  Six regime archetypes:

- 0 squeeze:           low volatility, narrowing range
- 1 strong_trend:      high ADX, directional move
- 2 weak_trend:        moderate ADX, slow drift
- 3 panic:             high volatility, sharp decline
- 4 momentum:          rising prices + rising volume
- 5 reversal:          declining prices + contracting volume

All operations are vectorized using Polars. No per-stock loops.
"""

import polars as pl
import numpy as np
from typing import Dict, List, Tuple
from core.logger import Logger

logger = Logger.get_logger("regime_profile", "trainhub")


class RegimeProfiler:
    """Analyze alpha performance across market regimes."""

    REGIME_NAMES = {
        0: "squeeze",
        1: "strong_trend",
        2: "weak_trend",
        3: "panic",
        4: "momentum",
        5: "reversal",
    }

    # Minimum days per (feature, regime) cell for reliable stats
    _MIN_DAYS = 10

    @classmethod
    def profile_regime_performance(
        cls,
        ic_df: pl.DataFrame,
        regime_df: pl.DataFrame,
    ) -> Tuple[pl.DataFrame, Dict[str, Dict]]:
        """Analyze each alpha's performance under different regimes.

        Args:
            ic_df: [date, feature, ic]
            regime_df: [date, symbol, regime_trend] or [date, regime_trend]
                       (market-level when symbol column absent)

        Returns:
            (regime_perf_df, regime_profiles)
            regime_perf_df: [feature, regime, mean_ic, hit_ratio, n_days]
            regime_profiles: {feature: {best_regime, worst_regime,
                                        regime_scores: {regime: score}}}
        """
        if ic_df.is_empty() or regime_df.is_empty():
            logger.warning("RegimeProfiler: empty input data")
            empty_df = pl.DataFrame({
                "feature": pl.Series([], dtype=pl.Utf8),
                "regime": pl.Series([], dtype=pl.Int8),
                "mean_ic": pl.Series([], dtype=pl.Float64),
                "hit_ratio": pl.Series([], dtype=pl.Float64),
                "n_days": pl.Series([], dtype=pl.Int32),
            })
            return empty_df, {}

        # Step 1: Aggregate regime to market level if symbol-level
        market_regime = cls._to_market_regime(regime_df)

        # Step 2: Join IC with regime
        joined = ic_df.join(market_regime, on="date", how="inner")

        if joined.is_empty():
            logger.warning("RegimeProfiler: no matching dates between IC and regime")
            empty_df = pl.DataFrame({
                "feature": pl.Series([], dtype=pl.Utf8),
                "regime": pl.Series([], dtype=pl.Int8),
                "mean_ic": pl.Series([], dtype=pl.Float64),
                "hit_ratio": pl.Series([], dtype=pl.Float64),
                "n_days": pl.Series([], dtype=pl.Int32),
            })
            return empty_df, {}

        # Step 3: Group by (feature, regime) — vectorized
        perf_df = joined.group_by(["feature", "regime_trend"]).agg([
            pl.col("ic").mean().alias("mean_ic"),
            (pl.col("ic") > 0).mean().alias("hit_ratio"),
            pl.col("date").n_unique().alias("n_days"),
        ]).rename({"regime_trend": "regime"})

        # Filter out cells with too few observations
        perf_df = perf_df.filter(pl.col("n_days") >= cls._MIN_DAYS)

        if perf_df.is_empty():
            logger.warning("RegimeProfiler: no regime cells with enough data")
            empty_df = pl.DataFrame({
                "feature": pl.Series([], dtype=pl.Utf8),
                "regime": pl.Series([], dtype=pl.Int8),
                "mean_ic": pl.Series([], dtype=pl.Float64),
                "hit_ratio": pl.Series([], dtype=pl.Float64),
                "n_days": pl.Series([], dtype=pl.Int32),
            })
            return empty_df, {}

        # Step 4: Build per-feature regime profiles
        regime_profiles = cls._build_profiles(perf_df)

        # Step 5: Summary log
        n_features = perf_df["feature"].n_unique()
        regimes_seen = sorted(perf_df["regime"].unique().to_list())
        regime_labels = [cls.REGIME_NAMES.get(r, str(r)) for r in regimes_seen]
        logger.info(
            f"  RegimeProfiler: {n_features} features profiled across "
            f"regimes [{', '.join(regime_labels)}]"
        )

        return perf_df, regime_profiles

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _to_market_regime(cls, regime_df: pl.DataFrame) -> pl.DataFrame:
        """Aggregate symbol-level regime to market-level (date, regime_trend).

        If regime_df already has only [date, regime_trend], return as-is.
        Otherwise, take the mode across symbols for each date.
        """
        if "symbol" not in regime_df.columns:
            # Already market-level
            return regime_df.select("date", pl.col("regime_trend").cast(pl.Int8))

        # Mode per date: pick the most frequent regime across symbols
        # Use group_by + agg with mode
        market = (
            regime_df
            .group_by("date")
            .agg(pl.col("regime_trend").mode().first().cast(pl.Int8).alias("regime_trend"))
            .select("date", "regime_trend")
        )
        return market

    @classmethod
    def _build_profiles(
        cls,
        perf_df: pl.DataFrame,
    ) -> Dict[str, Dict]:
        """Build per-feature regime profiles from aggregated performance.

        For each feature:
        - best_regime:  regime with highest mean_ic
        - worst_regime: regime with lowest mean_ic
        - regime_scores: each regime's mean_ic normalized to [0, 1]
        """
        features = perf_df["feature"].unique().to_list()
        profiles: Dict[str, Dict] = {}

        for feat in features:
            feat_data = perf_df.filter(pl.col("feature") == feat).sort("regime")

            if feat_data.is_empty():
                continue

            regimes = feat_data["regime"].to_list()
            mean_ics = feat_data["mean_ic"].to_list()

            # Best / worst by mean_ic
            best_idx = int(np.argmax(mean_ics))
            worst_idx = int(np.argmin(mean_ics))
            best_regime = regimes[best_idx]
            worst_regime = regimes[worst_idx]

            # Normalize regime_scores to [0, 1]
            ic_min = min(mean_ics)
            ic_max = max(mean_ics)
            ic_range = ic_max - ic_min
            if ic_range < 1e-8:
                regime_scores = {r: 0.5 for r in regimes}
            else:
                regime_scores = {
                    r: round((ic - ic_min) / ic_range, 4)
                    for r, ic in zip(regimes, mean_ics)
                }

            profiles[feat] = {
                "best_regime": best_regime,
                "worst_regime": worst_regime,
                "regime_scores": regime_scores,
            }

        return profiles
