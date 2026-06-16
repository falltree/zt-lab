"""Alpha Style Classifier.

Classifies alphas by their IC *behavior* rather than factor name.
Seven style archetypes based on how IC interacts with market conditions:

- reversal:              IC positive after price decline (oversold bounce)
- momentum:              IC aligned with prior return direction
- breakout:              IC positive when price breaks Bollinger bands
- trend_following:       IC stronger in trending markets (high ADX)
- mean_reversion:        IC stronger in range-bound markets (low ADX)
- volatility_expansion:  IC positively correlated with band_width change
- liquidity_rotation:    IC positively correlated with volume change

All operations are vectorized using Polars. No per-stock loops.
"""

import polars as pl
import numpy as np
from typing import Dict, List, Tuple
from core.logger import Logger

logger = Logger.get_logger("style_classifier", "trainhub")


class StyleClassifier:
    """Classify alpha features by IC behavior pattern."""

    STYLES = [
        "reversal",
        "momentum",
        "breakout",
        "trend_following",
        "mean_reversion",
        "volatility_expansion",
        "liquidity_rotation",
    ]

    # Minimum number of observations required for reliable correlation
    _MIN_OBS = 30

    @classmethod
    def classify_styles(
        cls,
        ic_df: pl.DataFrame,
        cs_df: pl.DataFrame,
    ) -> Tuple[pl.DataFrame, Dict[str, Dict]]:
        """Classify all alphas by IC behavior style.

        Args:
            ic_df: [date, feature, ic] IC time series
            cs_df: Cross-sectional data with at least:
                   [date, close, volume] and optionally [adx, ub, lb, mb, band_width]

        Returns:
            (style_df, style_profiles)
            style_df: [feature, style, confidence]
            style_profiles: {feature: {style, confidence, regime_profile}}
        """
        if ic_df.is_empty() or cs_df.is_empty():
            logger.warning("StyleClassifier: empty input data")
            empty_df = pl.DataFrame({
                "feature": pl.Series([], dtype=pl.Utf8),
                "style": pl.Series([], dtype=pl.Utf8),
                "confidence": pl.Series([], dtype=pl.Float64),
            })
            return empty_df, {}

        # Step 1: Compute market condition signals from cs_df
        market_signals = cls._compute_market_signals(cs_df)

        if market_signals.is_empty():
            logger.warning("StyleClassifier: could not compute market signals")
            empty_df = pl.DataFrame({
                "feature": pl.Series([], dtype=pl.Utf8),
                "style": pl.Series([], dtype=pl.Utf8),
                "confidence": pl.Series([], dtype=pl.Float64),
            })
            return empty_df, {}

        # Step 2: Pivot IC to wide format (date × feature)
        ic_pivot = ic_df.pivot(on="feature", index="date", values="ic")

        # Step 3: Join IC pivot with market signals
        joined = ic_pivot.join(market_signals, on="date", how="inner")

        if joined.is_empty() or joined.height < cls._MIN_OBS:
            logger.warning(
                f"StyleClassifier: insufficient joined data "
                f"({joined.height} rows, need {cls._MIN_OBS})"
            )
            empty_df = pl.DataFrame({
                "feature": pl.Series([], dtype=pl.Utf8),
                "style": pl.Series([], dtype=pl.Utf8),
                "confidence": pl.Series([], dtype=pl.Float64),
            })
            return empty_df, {}

        # Step 4: Compute style scores for each feature (vectorized)
        feature_cols = [c for c in ic_pivot.columns if c != "date"]
        style_scores = cls._compute_style_scores(joined, feature_cols)

        # Step 5: Assign best style per feature
        style_df, style_profiles = cls._assign_styles(style_scores, feature_cols)

        logger.info(
            f"  StyleClassifier: {len(feature_cols)} features classified → "
            + ", ".join(
                f"{s}={sum(1 for p in style_profiles.values() if p['style'] == s)}"
                for s in cls.STYLES
                if any(p['style'] == s for p in style_profiles.values())
            )
        )

        return style_df, style_profiles

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _compute_market_signals(cls, cs_df: pl.DataFrame) -> pl.DataFrame:
        """Derive market-condition signals from cross-sectional data.

        Aggregates to date level (mean across symbols) and computes:
        - ret_prior:      prior-day return (mean across symbols)
        - adx_level:      ADX level (if available, else proxy from close)
        - bw_change:      band_width % change (if available)
        - vol_change:     volume % change
        - breakout_flag:  1 when close > ub (if ub available)
        """
        # Aggregate to date level
        agg_exprs: list[pl.Expr] = [pl.col("close").mean().alias("close_mean")]

        if "adx" in cs_df.columns:
            agg_exprs.append(pl.col("adx").mean().alias("adx"))
        if "band_width" in cs_df.columns:
            agg_exprs.append(pl.col("band_width").mean().alias("band_width"))
        if "ub" in cs_df.columns:
            agg_exprs.append(pl.col("ub").mean().alias("ub"))
        if "volume" in cs_df.columns:
            agg_exprs.append(pl.col("volume").mean().alias("volume"))

        daily = cs_df.group_by("date").agg(agg_exprs).sort("date")

        # Prior return
        daily = daily.with_columns(
            pl.col("close_mean").pct_change(1).alias("ret_prior")
        )

        # ADX: use actual or proxy from return magnitude
        if "adx" not in daily.columns:
            daily = daily.with_columns(
                pl.col("ret_prior").abs().rolling_mean(14).alias("adx")
            )

        # Band-width change
        if "band_width" in daily.columns:
            daily = daily.with_columns(
                pl.col("band_width").pct_change(1).alias("bw_change")
            )
        else:
            daily = daily.with_columns(pl.lit(0.0).alias("bw_change"))

        # Volume change
        if "volume" in daily.columns:
            daily = daily.with_columns(
                pl.col("volume").pct_change(1).alias("vol_change")
            )
        else:
            daily = daily.with_columns(pl.lit(0.0).alias("vol_change"))

        # Breakout flag: close > ub
        if "ub" in daily.columns:
            daily = daily.with_columns(
                (pl.col("close_mean") > pl.col("ub")).cast(pl.Int8).alias("breakout_flag")
            )
        else:
            daily = daily.with_columns(pl.lit(0).cast(pl.Int8).alias("breakout_flag"))

        # Drop first row (NaN from pct_change)
        daily = daily.filter(pl.col("ret_prior").is_not_null())

        # Select only the signal columns needed downstream
        return daily.select(
            "date", "ret_prior", "adx", "bw_change", "vol_change", "breakout_flag"
        )

    @classmethod
    def _compute_style_scores(
        cls,
        joined: pl.DataFrame,
        feature_cols: List[str],
    ) -> Dict[str, Dict[str, float]]:
        """Compute style scores for every feature (vectorized correlation).

        Returns:
            {feature: {style_name: score}}
        """
        # Extract signal arrays once
        ret_prior = joined["ret_prior"].to_numpy()
        adx = joined["adx"].to_numpy()
        bw_change = joined["bw_change"].to_numpy()
        vol_change = joined["vol_change"].to_numpy()
        breakout_flag = joined["breakout_flag"].to_numpy().astype(float)

        # Pre-compute masks for conditional IC
        adx_median = np.nanmedian(adx)
        high_adx_mask = (~np.isnan(adx)) & (adx >= adx_median)
        low_adx_mask = (~np.isnan(adx)) & (adx < adx_median)

        style_scores: Dict[str, Dict[str, float]] = {}

        for feat in feature_cols:
            ic_arr = joined[feat].to_numpy()
            valid = ~np.isnan(ic_arr)

            scores: Dict[str, float] = {}
            for style_name in cls.STYLES:
                scores[style_name] = 0.0

            if valid.sum() < cls._MIN_OBS:
                style_scores[feat] = scores
                continue

            ic_clean = np.where(valid, ic_arr, 0.0)

            # reversal: IC negatively correlated with prior return
            # (IC positive when prior return negative → oversold bounce)
            scores["reversal"] = -cls._safe_corr(ic_clean, ret_prior, valid)

            # momentum: IC positively correlated with prior return
            scores["momentum"] = cls._safe_corr(ic_clean, ret_prior, valid)

            # trend_following: mean IC in high-ADX periods
            mask_trend = valid & high_adx_mask
            if mask_trend.sum() >= cls._MIN_OBS:
                scores["trend_following"] = float(np.mean(ic_clean[mask_trend]))
            else:
                scores["trend_following"] = 0.0

            # mean_reversion: mean IC in low-ADX periods
            mask_rev = valid & low_adx_mask
            if mask_rev.sum() >= cls._MIN_OBS:
                scores["mean_reversion"] = float(np.mean(ic_clean[mask_rev]))
            else:
                scores["mean_reversion"] = 0.0

            # volatility_expansion: IC correlated with band_width change
            scores["volatility_expansion"] = cls._safe_corr(
                ic_clean, bw_change, valid
            )

            # liquidity_rotation: IC correlated with volume change
            scores["liquidity_rotation"] = cls._safe_corr(
                ic_clean, vol_change, valid
            )

            # breakout: mean IC on breakout days
            mask_break = valid & (breakout_flag > 0)
            if mask_break.sum() >= 10:
                scores["breakout"] = float(np.mean(ic_clean[mask_break]))
            else:
                scores["breakout"] = 0.0

            style_scores[feat] = scores

        return style_scores

    @classmethod
    def _assign_styles(
        cls,
        style_scores: Dict[str, Dict[str, float]],
        feature_cols: List[str],
    ) -> Tuple[pl.DataFrame, Dict[str, Dict]]:
        """Pick the dominant style per feature and compute confidence.

        Confidence = softmax-like normalization of the best score against
        the second-best, mapped to [0, 1].
        """
        rows: List[Dict] = []
        profiles: Dict[str, Dict] = {}

        for feat in feature_cols:
            scores = style_scores.get(feat, {})
            if not scores:
                continue

            sorted_styles = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            best_style, best_score = sorted_styles[0]
            second_score = sorted_styles[1][1] if len(sorted_styles) > 1 else 0.0

            # Confidence: how much better is the best vs second
            score_range = best_score - second_score
            total_abs = sum(abs(v) for v in scores.values())
            if total_abs > 1e-8:
                confidence = min(abs(best_score) / total_abs, 1.0)
            else:
                confidence = 0.0

            # Build regime_profile: style → relative score
            max_abs = max(abs(v) for v in scores.values()) if scores else 1.0
            max_abs = max(max_abs, 1e-8)
            regime_profile = {
                s: round(v / max_abs, 4) for s, v in scores.items()
            }

            rows.append({
                "feature": feat,
                "style": best_style,
                "confidence": round(confidence, 4),
            })
            profiles[feat] = {
                "style": best_style,
                "confidence": round(confidence, 4),
                "regime_profile": regime_profile,
            }

        if not rows:
            style_df = pl.DataFrame({
                "feature": pl.Series([], dtype=pl.Utf8),
                "style": pl.Series([], dtype=pl.Utf8),
                "confidence": pl.Series([], dtype=pl.Float64),
            })
            return style_df, {}

        style_df = pl.DataFrame(rows)
        return style_df, profiles

    @staticmethod
    def _safe_corr(
        x: np.ndarray,
        y: np.ndarray,
        valid: np.ndarray,
    ) -> float:
        """Compute Pearson correlation with NaN masking."""
        mask = valid & (~np.isnan(y))
        n = mask.sum()
        if n < 20:
            return 0.0
        xm = x[mask]
        ym = y[mask]
        xm_c = xm - xm.mean()
        ym_c = ym - ym.mean()
        denom = np.sqrt((xm_c ** 2).sum() * (ym_c ** 2).sum())
        if denom < 1e-10:
            return 0.0
        return float(np.clip((xm_c * ym_c).sum() / denom, -1.0, 1.0))
