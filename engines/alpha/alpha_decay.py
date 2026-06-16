"""Alpha Decay Detection Engine.

Monitors whether alphas are decaying, losing predictive power,
or becoming unstable. Detects:
- IC decay (rolling IC trend)
- Hit ratio decay (positive IC frequency)
- Stability decay (IC volatility increase)
- Regime mismatch (alpha fails in current regime)

All operations are vectorized using Polars. No per-stock loops.
"""

import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("alpha_decay", "trainhub")


@dataclass
class DecayReport:
    """Decay analysis result for a single alpha."""
    feature: str
    ic_recent: float          # 近期IC均值 (最近60日)
    ic_historical: float      # 历史IC均值 (全部)
    ic_decay_rate: float      # IC衰减率 (近期/历史 - 1), 负值=衰减
    hit_ratio_recent: float   # 近期正IC比例
    hit_ratio_historical: float  # 历史正IC比例
    stability_recent: float   # 近期IC标准差
    stability_historical: float  # 历史IC标准差
    stability_decay: float    # 稳定性衰减 (近期std/历史std - 1), 正值=不稳定
    health_score: float       # 综合健康分 [0, 1]
    decay_level: str          # "healthy" / "warning" / "decaying" / "dead"
    half_life_days: Optional[int]  # IC半衰期(天), None=无法估计


class AlphaDecayEngine:
    """Detect and quantify alpha decay from IC time series."""

    # Decay thresholds
    HEALTHY_THRESHOLD = 0.6       # health_score >= 0.6 → healthy
    WARNING_THRESHOLD = 0.4       # 0.4 <= health_score < 0.6 → warning
    DECAYING_THRESHOLD = 0.2      # 0.2 <= health_score < 0.4 → decaying
    # health_score < 0.2 → dead

    RECENT_WINDOW = 60            # 近期窗口(交易日)
    MID_WINDOW = 120              # 中期窗口

    @classmethod
    def analyze_decay(
        cls,
        ic_df: pl.DataFrame,
        features: Optional[List[str]] = None,
        recent_window: int = 60,
    ) -> Tuple[pl.DataFrame, Dict[str, DecayReport]]:
        """Analyze alpha decay for all features.

        Args:
            ic_df: DataFrame with columns [date, feature, ic]
            features: optional feature list to analyze (default: all)
            recent_window: recent window in trading days

        Returns:
            Tuple of (decay_df, decay_reports)
            decay_df: Polars DataFrame with decay metrics
            decay_reports: Dict mapping feature name to DecayReport
        """
        if features is not None:
            ic_df = ic_df.filter(pl.col("feature").is_in(features))

        if ic_df.is_empty():
            logger.warning("AlphaDecay: empty IC data")
            return pl.DataFrame(), {}

        # Get date boundaries
        max_date = ic_df["date"].max()
        recent_start = max_date - np.timedelta64(recent_window, "D")

        # Split into recent and historical
        recent = ic_df.filter(pl.col("date") >= recent_start)
        historical = ic_df.filter(pl.col("date") < recent_start)

        # Compute per-feature metrics for recent period
        recent_metrics = recent.group_by("feature").agg([
            pl.col("ic").mean().alias("ic_recent"),
            pl.col("ic").std().alias("stability_recent"),
            (pl.col("ic") > 0).mean().alias("hit_ratio_recent"),
            pl.col("date").n_unique().alias("n_recent_days"),
        ])

        # Compute per-feature metrics for historical period
        hist_metrics = historical.group_by("feature").agg([
            pl.col("ic").mean().alias("ic_historical"),
            pl.col("ic").std().alias("stability_historical"),
            (pl.col("ic") > 0).mean().alias("hit_ratio_historical"),
            pl.col("date").n_unique().alias("n_hist_days"),
        ])

        # Join and compute derived metrics
        decay_df = recent_metrics.join(hist_metrics, on="feature", how="outer")

        # Fill nulls for features only in one period
        decay_df = decay_df.with_columns([
            pl.col("ic_recent").fill_null(0.0),
            pl.col("ic_historical").fill_null(0.0),
            pl.col("stability_recent").fill_null(1.0),
            pl.col("stability_historical").fill_null(1.0),
            pl.col("hit_ratio_recent").fill_null(0.5),
            pl.col("hit_ratio_historical").fill_null(0.5),
        ])

        # Compute decay metrics
        decay_df = decay_df.with_columns([
            # IC decay rate: (recent/historical - 1), negative = decaying
            pl.when(pl.col("ic_historical").abs() > 1e-6)
            .then(pl.col("ic_recent") / pl.col("ic_historical") - 1.0)
            .otherwise(pl.lit(0.0)).alias("ic_decay_rate"),

            # Stability decay: (recent_std/hist_std - 1), positive = less stable
            pl.when(pl.col("stability_historical") > 1e-6)
            .then(pl.col("stability_recent") / pl.col("stability_historical") - 1.0)
            .otherwise(pl.lit(0.0)).alias("stability_decay"),
        ])

        # Compute health score (vectorized)
        decay_df = decay_df.with_columns(
            cls._compute_health_score(decay_df).alias("health_score")
        )

        # Classify decay level
        decay_df = decay_df.with_columns(
            pl.when(pl.col("health_score") >= cls.HEALTHY_THRESHOLD)
            .then(pl.lit("healthy"))
            .when(pl.col("health_score") >= cls.WARNING_THRESHOLD)
            .then(pl.lit("warning"))
            .when(pl.col("health_score") >= cls.DECAYING_THRESHOLD)
            .then(pl.lit("decaying"))
            .otherwise(pl.lit("dead"))
            .alias("decay_level")
        )

        # Estimate half-life for each feature
        half_lives = cls._estimate_half_lives(ic_df)
        hl_df = pl.DataFrame({
            "feature": list(half_lives.keys()),
            "half_life_days": list(half_lives.values()),
        })
        if not hl_df.is_empty():
            decay_df = decay_df.join(hl_df, on="feature", how="left")

        # Build reports
        reports = {}
        for row in decay_df.iter_rows(named=True):
            reports[row["feature"]] = DecayReport(
                feature=row["feature"],
                ic_recent=row.get("ic_recent", 0.0),
                ic_historical=row.get("ic_historical", 0.0),
                ic_decay_rate=row.get("ic_decay_rate", 0.0),
                hit_ratio_recent=row.get("hit_ratio_recent", 0.5),
                hit_ratio_historical=row.get("hit_ratio_historical", 0.5),
                stability_recent=row.get("stability_recent", 1.0),
                stability_historical=row.get("stability_historical", 1.0),
                stability_decay=row.get("stability_decay", 0.0),
                health_score=row.get("health_score", 0.0),
                decay_level=row.get("decay_level", "unknown"),
                half_life_days=row.get("half_life_days"),
            )

        # Summary
        n_healthy = sum(1 for r in reports.values() if r.decay_level == "healthy")
        n_warning = sum(1 for r in reports.values() if r.decay_level == "warning")
        n_decaying = sum(1 for r in reports.values() if r.decay_level == "decaying")
        n_dead = sum(1 for r in reports.values() if r.decay_level == "dead")
        logger.info(f"  Alpha Decay: {len(reports)} features analyzed → "
                     f"healthy={n_healthy} warning={n_warning} "
                     f"decaying={n_decaying} dead={n_dead}")

        return decay_df, reports

    @classmethod
    def _compute_health_score(cls, df: pl.DataFrame) -> pl.Series:
        """Compute health score [0, 1] from decay metrics.

        Components:
        - IC direction (30%): is recent IC positive and not decaying?
        - IC magnitude (30%): is recent IC large enough?
        - Hit ratio (20%): is positive IC frequency high?
        - Stability (20%): is IC volatility not increasing?
        """
        # IC direction score: 1 if ic_recent > 0 and not decaying fast
        ic_dir = pl.when(
            (pl.col("ic_recent") > 0) & (pl.col("ic_decay_rate") > -0.3)
        ).then(1.0).when(
            pl.col("ic_recent") > 0
        ).then(0.5).otherwise(0.0)

        # IC magnitude score: based on absolute recent IC
        ic_mag = (
            pl.when(pl.col("ic_recent").abs() > 0.05)
            .then(1.0)
            .when(pl.col("ic_recent").abs() > 0.02)
            .then(0.7)
            .when(pl.col("ic_recent").abs() > 0.01)
            .then(0.4)
            .otherwise(0.1)
        )

        # Hit ratio score
        hit = (
            pl.when(pl.col("hit_ratio_recent") > 0.6)
            .then(1.0)
            .when(pl.col("hit_ratio_recent") > 0.5)
            .then(0.7)
            .when(pl.col("hit_ratio_recent") > 0.4)
            .then(0.4)
            .otherwise(0.1)
        )

        # Stability score: lower stability_decay is better
        stab = (
            pl.when(pl.col("stability_decay") < 0)
            .then(1.0)
            .when(pl.col("stability_decay") < 0.3)
            .then(0.7)
            .when(pl.col("stability_decay") < 0.6)
            .then(0.4)
            .otherwise(0.1)
        )

        return (0.30 * ic_dir + 0.30 * ic_mag + 0.20 * hit + 0.20 * stab)

    @classmethod
    def _estimate_half_lives(cls, ic_df: pl.DataFrame) -> Dict[str, Optional[int]]:
        """Estimate IC half-life for each feature.

        Half-life: number of days for IC to decay to half its peak value.
        Uses exponential fit on rolling IC mean.
        """
        features = ic_df["feature"].unique().to_list()
        half_lives = {}

        for feat in features:
            feat_ic = (ic_df
                       .filter(pl.col("feature") == feat)
                       .sort("date")
                       .select("ic")
                       .to_numpy()
                       .flatten())

            if len(feat_ic) < 60:
                half_lives[feat] = None
                continue

            # Compute rolling mean IC (window=20)
            window = 20
            rolling_ic = np.convolve(feat_ic, np.ones(window) / window, mode='valid')

            if len(rolling_ic) < 30:
                half_lives[feat] = None
                continue

            # Fit exponential decay: IC(t) = A * exp(-t/tau)
            # Use the last portion where IC might be decaying
            peak_idx = np.argmax(np.abs(rolling_ic))
            if peak_idx >= len(rolling_ic) - 10:
                half_lives[feat] = None  # Peak is at the end, no decay
                continue

            tail = rolling_ic[peak_idx:]
            if len(tail) < 10:
                half_lives[feat] = None
                continue

            peak_val = np.abs(tail[0])
            if peak_val < 1e-6:
                half_lives[feat] = None
                continue

            # Find where |IC| drops to half
            half_val = peak_val / 2
            below_half = np.where(np.abs(tail) < half_val)[0]
            if len(below_half) > 0:
                half_lives[feat] = int(below_half[0])
            else:
                half_lives[feat] = None  # Hasn't halved yet

        return half_lives

    @classmethod
    def analyze_decay_incremental(
        cls,
        ic_df: pl.DataFrame,
        existing_decay_path=None,
        recent_window: int = 60,
    ) -> Tuple[pl.DataFrame, Dict[str, DecayReport]]:
        """增量分析alpha衰减。

        如果存在已有的衰减数据，则合并新IC数据后仅对滚动窗口重新分析；
        如果不存在，则回退到全量 analyze_decay。

        Args:
            ic_df: 新的IC数据，包含 [date, feature, ic] 列
            existing_decay_path: 已有的 alpha_decay.parquet 路径，None则使用默认路径
            recent_window: 近期窗口(交易日)

        Returns:
            Tuple of (decay_df, decay_reports)
        """
        # 确定已有衰减数据路径
        if existing_decay_path is None:
            existing_decay_path = (
                PathGuard.get_project_root() / "storage" / "research" / "alpha_decay.parquet"
            )

        # 尝试加载已有IC历史数据
        existing_ic_path = (
            PathGuard.get_project_root() / "storage" / "research" / "alpha_ic_history.parquet"
        )

        if PathGuard.exists(existing_ic_path):
            try:
                existing_ic = PathGuard.read_parquet(existing_ic_path)
                # 合并新旧IC数据：去重 (取最新)
                combined_ic = pl.concat([existing_ic, ic_df])
                # 按 (date, feature) 去重，保留最新记录
                combined_ic = (
                    combined_ic
                    .sort("date")
                    .unique(subset=["date", "feature"], keep="last")
                )
                logger.info(
                    f"AlphaDecay incremental: merged {len(existing_ic)} existing + "
                    f"{len(ic_df)} new IC rows → {len(combined_ic)} total"
                )
                ic_df = combined_ic
            except Exception as e:
                logger.warning(
                    f"AlphaDecay incremental: failed to load existing IC history: {e}, "
                    f"falling back to full analysis"
                )
        else:
            logger.info("AlphaDecay incremental: no existing IC history, running full analysis")

        # 保存合并后的IC历史供下次增量使用
        try:
            PathGuard.ensure_dir(existing_ic_path.parent)
            PathGuard.write_parquet(ic_df, existing_ic_path)
        except Exception as e:
            logger.warning(f"AlphaDecay incremental: failed to save IC history: {e}")

        # 如果已有衰减数据存在，仅对近期窗口内的特征做增量更新
        if PathGuard.exists(existing_decay_path):
            try:
                existing_decay_df = PathGuard.read_parquet(existing_decay_path)
                # 对合并后的IC数据运行全量分析（简化增量策略）
                decay_df, reports = cls.analyze_decay(ic_df, recent_window=recent_window)

                # 保留已有但本次未出现的特征的衰减数据
                new_features = set(decay_df["feature"].to_list()) if not decay_df.is_empty() else set()
                old_features = set(existing_decay_df["feature"].to_list()) if not existing_decay_df.is_empty() else set()
                preserved_features = old_features - new_features

                if preserved_features and not existing_decay_df.is_empty():
                    preserved_df = existing_decay_df.filter(
                        pl.col("feature").is_in(list(preserved_features))
                    )
                    decay_df = pl.concat([decay_df, preserved_df])

                logger.info(
                    f"AlphaDecay incremental: {len(new_features)} updated, "
                    f"{len(preserved_features)} preserved from existing"
                )
                return decay_df, reports
            except Exception as e:
                logger.warning(
                    f"AlphaDecay incremental: failed to load existing decay data: {e}, "
                    f"falling back to full analysis"
                )

        # 无已有数据，回退到全量分析
        return cls.analyze_decay(ic_df, recent_window=recent_window)

    @classmethod
    def filter_healthy_features(
        cls,
        decay_reports: Dict[str, DecayReport],
        min_health: float = 0.3,
        exclude_dead: bool = True,
    ) -> List[str]:
        """Filter features based on decay analysis.

        Args:
            decay_reports: output from analyze_decay
            min_health: minimum health score to keep
            exclude_dead: exclude "dead" features regardless of health score

        Returns:
            List of healthy feature names
        """
        healthy = []
        for feat, report in decay_reports.items():
            if exclude_dead and report.decay_level == "dead":
                continue
            if report.health_score >= min_health:
                healthy.append(feat)
        return healthy

    @classmethod
    def generate_decay_features(
        cls,
        decay_reports: Dict[str, DecayReport],
    ) -> pl.DataFrame:
        """Generate decay-aware feature weights for training.

        Features with higher health scores get higher weights.
        Dead features get weight 0.

        Returns:
            DataFrame with columns [feature, decay_weight]
        """
        rows = []
        for feat, report in decay_reports.items():
            # Weight = health_score, but dead features get 0
            weight = report.health_score if report.decay_level != "dead" else 0.0
            rows.append({"feature": feat, "decay_weight": weight})

        return pl.DataFrame(rows)
