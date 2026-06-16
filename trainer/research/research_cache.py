import gc
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.path_guard import PathGuard
from core.logger import Logger
from trainer.features.feature_store import FeatureStore
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("research_cache", "trainhub")


class ResearchCache:
    """Unified Research Cache - Daily IC Matrix as core intermediate asset.

    Architecture: Feature Matrix → Daily IC Matrix → All Research Analytics
    Principle: "一次重计算，无限轻分析" (One heavy compute, infinite light analysis)

    All analysis methods (regime IC, rolling IC, drift, stability, feature audit)
    operate on daily_ic_matrix, NEVER re-scan the feature matrix.
    """

    def __init__(self):
        self._daily_ic: Optional[pl.DataFrame] = None
        self._regime_map: Optional[pl.DataFrame] = None
        self._feature_stats: Optional[pl.DataFrame] = None

    def set_daily_ic(self, daily_ic_df: pl.DataFrame):
        self._daily_ic = daily_ic_df

    def set_regime_map(self, regime_map: pl.DataFrame):
        self._regime_map = regime_map

    def get_daily_ic(self) -> Optional[pl.DataFrame]:
        return self._daily_ic

    def get_regime_map(self) -> Optional[pl.DataFrame]:
        return self._regime_map

    def get_feature_stats(self) -> Optional[pl.DataFrame]:
        return self._feature_stats

    # ================================================================
    # Core: Daily IC Matrix Computation
    # ================================================================

    def compute_daily_ic_matrix(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        return_col: str = "excess_return_5d",
        n_sample_dates: int = 60,
    ) -> pl.DataFrame:
        if return_col not in df.columns:
            logger.error(f"Return column '{return_col}' not found")
            return pl.DataFrame()

        valid_features = [f for f in feature_cols if f in df.columns]
        if not valid_features:
            return pl.DataFrame()

        dates, df = self._sample_and_rank(df, return_col, n_sample_dates)
        rows = self._compute_group_ic(df, valid_features, dates)

        daily_ic_df = pl.DataFrame(rows) if rows else pl.DataFrame()
        self._daily_ic = daily_ic_df
        logger.info(f"  Daily IC matrix: {len(daily_ic_df):,} entries ({len(dates)} dates x {len(valid_features)} features)")
        return daily_ic_df

    def compute_daily_ic_matrix_streaming(
        self,
        base_df: pl.DataFrame,
        feature_store: FeatureStore,
        feature_cols: List[str],
        return_col: str = "excess_return_5d",
        n_sample_dates: int = 60,
    ) -> pl.DataFrame:
        if return_col not in base_df.columns:
            logger.error(f"Return column '{return_col}' not found")
            return pl.DataFrame()

        manifest = feature_store.get_manifest()
        if manifest is None:
            logger.error("Feature store manifest not found")
            return pl.DataFrame()

        dates, ranked_base = self._sample_and_rank(base_df, return_col, n_sample_dates)
        sample_dates_set = set(dates)
        return_rank_df = ranked_base.select(["symbol", "date", "_return_rank"])

        group_features: Dict[str, List[str]] = {}
        for feat in feature_cols:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) == 0:
                continue
            group_name = matches["group"][0]
            group_features.setdefault(group_name, []).append(feat)

        all_rows: List[dict] = []
        processed_groups = 0
        total_groups = len(group_features)

        for group_name, group_feats in group_features.items():
            processed_groups += 1
            logger.info(f"  IC group [{group_name}] ({processed_groups}/{total_groups}): {len(group_feats)} features")

            # Use scan_parquet with date predicate pushdown for faster loading
            group_df = feature_store.load_group_filtered(
                group_name, group_feats,
                label_df=return_rank_df,
            )
            if group_df is None:
                # Fallback to regular load + filter
                group_df = feature_store.load_group(group_name)
                if group_df is None:
                    continue
                group_df = group_df.filter(pl.col("date").is_in(sample_dates_set))
                group_df = group_df.join(return_rank_df, on=["symbol", "date"], how="inner")

            available_feats = [f for f in group_feats if f in group_df.columns]
            if not available_feats:
                del group_df
                continue

            rows = self._compute_group_ic(group_df, available_feats, dates)
            all_rows.extend(rows)

            del group_df
            gc.collect()
            if processed_groups % 3 == 0:
                MemoryManager.log_status(f"IC progress ({processed_groups}/{total_groups})")

        daily_ic_df = pl.DataFrame(all_rows) if all_rows else pl.DataFrame()
        self._daily_ic = daily_ic_df
        logger.info(f"  Daily IC matrix: {len(daily_ic_df):,} entries ({len(dates)} dates x {len(feature_cols)} features)")
        return daily_ic_df

    # ================================================================
    # Private: Core IC Computation
    # ================================================================

    def _sample_and_rank(
        self, df: pl.DataFrame, return_col: str, n_sample_dates: int
    ) -> Tuple[List, pl.DataFrame]:
        dates = sorted(df["date"].unique().to_list())
        n_dates = len(dates)

        if n_sample_dates > 0 and n_sample_dates < n_dates:
            rng = np.random.RandomState(42)
            sample_idx = sorted(rng.choice(n_dates, n_sample_dates, replace=False))
            sample_dates = set(dates[i] for i in sample_idx)
            df = df.filter(pl.col("date").is_in(sample_dates))
            dates = sorted(df["date"].unique().to_list())
            logger.info(f"  Sampled {len(dates)} dates from {n_dates}")

        df = df.with_columns(
            pl.col(return_col).rank(method="average").over("date").alias("_return_rank")
        )
        return dates, df

    def _compute_group_ic(
        self, df: pl.DataFrame, feature_cols: List[str], dates: List
    ) -> List[dict]:
        """Vectorized IC computation: compute all features' IC for all dates at once."""
        rank_exprs = [
            pl.col(f).rank(method="average").over("date").alias(f"{f}_rank")
            for f in feature_cols
        ]
        df = df.with_columns(rank_exprs)
        rank_cols = [f"{f}_rank" for f in feature_cols]

        # Vectorized: compute daily IC for all features at once using group_by
        daily_ic = df.group_by("date").agg([
            pl.col("_return_rank").alias("_return"),
            *[pl.col(rc).alias(rc) for rc in rank_cols],
        ])

        rows: List[dict] = []
        for row in daily_ic.iter_rows(named=True):
            n_stocks = len(row["_return"])
            if n_stocks < 50:
                continue

            y = np.array(row["_return"], dtype=np.float64)
            y_dm = y - y.mean()
            y_ss = np.dot(y_dm, y_dm)

            if y_ss < 1e-10:
                continue

            for j, feat in enumerate(feature_cols):
                x = np.array(row[f"{feat}_rank"], dtype=np.float64)
                valid = np.isfinite(x) & np.isfinite(y)
                if valid.sum() < 30:
                    continue
                x_v = x[valid]
                y_v = y[valid]
                x_dm = x_v - x_v.mean()
                y_dm = y_v - y_v.mean()
                denom = np.sqrt(np.dot(x_dm, x_dm) * np.dot(y_dm, y_dm))
                if denom < 1e-10:
                    continue
                ic = float(np.dot(x_dm, y_dm) / denom)
                rows.append({"date": row["date"], "feature": feat, "ic": ic})

        return rows

    # ================================================================
    # Analysis: All from daily_ic_matrix (NO re-scanning feature data)
    # ================================================================

    def compute_feature_stats(self) -> pl.DataFrame:
        if self._daily_ic is None:
            logger.error("Daily IC matrix not computed yet")
            return pl.DataFrame()

        stats = self._daily_ic.group_by("feature").agg([
            pl.col("ic").mean().alias("ic_mean"),
            pl.col("ic").std().alias("ic_std"),
            (pl.col("ic").mean() / (pl.col("ic").std() + 1e-10)).alias("ic_ir"),
            pl.col("ic").count().alias("n_days"),
            (pl.col("ic") > 0).mean().alias("pos_rate"),
            pl.col("ic").median().alias("ic_median"),
        ]).with_columns(
            ((pl.col("ic_mean").abs() >= 0.01) & (pl.col("ic_ir").abs() >= 0.3)).alias("is_significant")
        ).sort("ic_mean", descending=True)

        self._feature_stats = stats
        n_sig = stats.filter(pl.col("is_significant")).height
        logger.info(f"  Feature stats: {len(stats)} features, {n_sig} significant")
        return stats

    def compute_regime_ic(self, regime_col: str = "regime_trend") -> pl.DataFrame:
        if self._daily_ic is None:
            logger.error("Daily IC matrix not computed yet")
            return pl.DataFrame()
        if self._regime_map is None:
            logger.error("Regime map not set")
            return pl.DataFrame()

        from trainer.regime.regime_features import REGIME_NAMES

        regime_map = self._regime_map.with_columns(
            pl.col(regime_col).map_elements(
                lambda x: REGIME_NAMES.get(x, f"regime_{x}"), return_dtype=pl.Utf8
            ).alias("regime")
        )

        daily_ic = self._daily_ic.join(
            regime_map.select(["date", "regime"]),
            on="date", how="left"
        )

        regime_ic = daily_ic.group_by(["feature", "regime"]).agg([
            pl.col("ic").mean().alias("ic_mean"),
            pl.col("ic").std().alias("ic_std"),
            (pl.col("ic").mean() / (pl.col("ic").std() + 1e-10)).alias("ic_ir"),
            pl.col("ic").count().alias("n_days"),
            (pl.col("ic") > 0).mean().alias("pos_rate"),
        ]).with_columns(
            ((pl.col("ic_mean").abs() >= 0.01) & (pl.col("ic_ir").abs() >= 0.3)).alias("is_significant")
        )

        logger.info(f"  Regime IC: {len(regime_ic)} entries")
        return regime_ic

    def compute_rolling_ic(self, window: int = 20) -> pl.DataFrame:
        if self._daily_ic is None:
            return pl.DataFrame()

        pivot = self._daily_ic.pivot(
            on="feature", index="date", values="ic"
        ).sort("date")

        features = [c for c in pivot.columns if c != "date"]
        rolling_exprs = [
            pl.col(feat).rolling_mean(window_size=window).alias(f"rolling_{feat}")
            for feat in features
        ]
        return pivot.with_columns(rolling_exprs)

    def _assign_date_buckets(self, n_buckets: int) -> pl.DataFrame:
        dates = sorted(self._daily_ic["date"].unique().to_list())
        n_dates = len(dates)
        bucket_size = n_dates // n_buckets
        buckets = []
        for i, d in enumerate(dates):
            b = min(i // bucket_size, n_buckets - 1)
            buckets.append(b)
        return pl.DataFrame({"date": dates, "_bucket": buckets})

    def compute_ic_decay(self, n_buckets: int = 4) -> pl.DataFrame:
        if self._daily_ic is None:
            return pl.DataFrame()

        date_bucket_df = self._assign_date_buckets(n_buckets)
        daily_ic = self._daily_ic.join(date_bucket_df, on="date", how="left")

        bucket_stats = daily_ic.group_by(["feature", "_bucket"]).agg(
            pl.col("ic").mean().alias("ic_mean")
        )

        result = bucket_stats.pivot(
            on="_bucket", index="feature", values="ic_mean"
        ).sort("feature")

        rename_map = {}
        for c in result.columns:
            if c != "feature":
                try:
                    b = int(c)
                    rename_map[c] = f"ic_bucket_{b + 1}"
                except ValueError:
                    pass
        if rename_map:
            result = result.rename(rename_map)

        decay_cols = [f"ic_bucket_{b + 1}" for b in range(n_buckets)]
        if all(c in result.columns for c in decay_cols):
            first = pl.col(decay_cols[0])
            last = pl.col(decay_cols[-1])
            result = result.with_columns(
                pl.when(first.abs() > 1e-6)
                .then(last / first)
                .otherwise(0.0)
                .alias("ic_decay_ratio")
            )

        return result

    def compute_stability(self, n_buckets: int = 4) -> pl.DataFrame:
        if self._daily_ic is None:
            return pl.DataFrame()

        date_bucket_df = self._assign_date_buckets(n_buckets)
        daily_ic = self._daily_ic.join(date_bucket_df, on="date", how="left")

        bucket_means = daily_ic.group_by(["feature", "_bucket"]).agg(
            pl.col("ic").mean().alias("bucket_ic")
        )

        overall_means = daily_ic.group_by("feature").agg(
            pl.col("ic").mean().alias("overall_ic")
        )

        bucket_means = bucket_means.join(overall_means, on="feature", how="left")
        bucket_means = bucket_means.with_columns(
            (pl.col("bucket_ic") * pl.col("overall_ic") > 0).alias("same_sign")
        )

        stability = bucket_means.group_by("feature").agg(
            pl.col("same_sign").mean().alias("ic_stability")
        )

        return stability

    def compute_drift(self) -> pl.DataFrame:
        if self._daily_ic is None:
            return pl.DataFrame()

        dates = sorted(self._daily_ic["date"].unique().to_list())
        n_dates = len(dates)
        half = n_dates // 2

        first_half = set(dates[:half])
        second_half = set(dates[half:])

        daily_ic = self._daily_ic.with_columns(
            pl.when(pl.col("date").is_in(first_half))
            .then(pl.lit("first"))
            .otherwise(pl.lit("second"))
            .alias("half")
        )

        half_means = daily_ic.group_by(["feature", "half"]).agg(
            pl.col("ic").mean().alias("half_ic")
        )

        first = half_means.filter(pl.col("half") == "first").select(
            "feature", pl.col("half_ic").alias("ic_first")
        )
        second = half_means.filter(pl.col("half") == "second").select(
            "feature", pl.col("half_ic").alias("ic_second")
        )

        drift = first.join(second, on="feature", how="outer")
        drift = drift.with_columns([
            ((pl.col("ic_second") - pl.col("ic_first")).abs() / (pl.col("ic_first").abs() + 1e-10)).alias("ic_drift"),
            pl.when(pl.col("ic_first") * pl.col("ic_second") > 0)
            .then(pl.lit("same"))
            .otherwise(pl.lit("reversed"))
            .alias("drift_direction"),
        ])

        return drift

    def compute_feature_audit(self) -> pl.DataFrame:
        if self._daily_ic is None:
            return pl.DataFrame()

        stats = self.compute_feature_stats()
        stability = self.compute_stability()
        drift = self.compute_drift()
        decay = self.compute_ic_decay(n_buckets=4)

        result = stats.join(stability, on="feature", how="left")
        result = result.join(
            drift.select(["feature", "ic_drift", "drift_direction"]),
            on="feature", how="left",
        )

        decay_select = ["feature", "ic_decay_ratio"]
        decay_bucket_cols = [c for c in decay.columns if c.startswith("ic_bucket_")]
        decay_select.extend(decay_bucket_cols)
        if "ic_decay_ratio" in decay.columns:
            result = result.join(decay.select(decay_select), on="feature", how="left")

        result = result.with_columns(
            self._quality_score_expr().alias("quality_score")
        )

        return result.sort("quality_score", descending=True)

    # ================================================================
    # Utility: Vectorized Score IC (for WalkForward / AlphaDrift)
    # ================================================================

    @staticmethod
    def vectorized_score_ic(
        df: pl.DataFrame,
        score_col: str = "score",
        return_col: str = "excess_return_5d",
        min_stocks: int = 30,
    ) -> Tuple[float, float]:
        """Vectorized score IC: group_by date + batch Pearson. Faster than date loop."""
        if score_col not in df.columns or return_col not in df.columns:
            return 0.0, 0.0

        df = df.with_columns([
            pl.col(score_col).rank(method="average").over("date").alias("_s_rank"),
            pl.col(return_col).rank(method="average").over("date").alias("_r_rank"),
        ])

        # Aggregate by date, then compute IC in batch
        daily = df.group_by("date").agg([
            pl.col("_s_rank").alias("_s"),
            pl.col("_r_rank").alias("_r"),
        ])

        daily_ics = []
        for row in daily.iter_rows(named=True):
            x = np.array(row["_s"], dtype=np.float64)
            y = np.array(row["_r"], dtype=np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.sum() < min_stocks:
                continue
            x, y = x[valid], y[valid]
            x_dm = x - x.mean()
            y_dm = y - y.mean()
            denom = np.sqrt(np.dot(x_dm, x_dm) * np.dot(y_dm, y_dm))
            if denom < 1e-10:
                continue
            corr = np.dot(x_dm, y_dm) / denom
            if np.isfinite(corr):
                daily_ics.append(corr)

        if not daily_ics:
            return 0.0, 0.0

        ic_arr = np.array(daily_ics)
        ic_mean = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr))
        ic_ir = ic_mean / (ic_std + 1e-10)
        return ic_mean, ic_ir

    @staticmethod
    def vectorized_regime_score_ic(
        df: pl.DataFrame,
        regime_col: str = "regime_trend",
        score_col: str = "score",
        return_col: str = "excess_return_5d",
        min_stocks: int = 20,
    ) -> Dict[str, Dict]:
        if regime_col not in df.columns:
            return {}

        from trainer.regime.regime_features import REGIME_NAMES

        regime_values = sorted([v for v in df[regime_col].unique().to_list() if v is not None])
        results = {}

        for rv in regime_values:
            name = REGIME_NAMES.get(rv, f"regime_{rv}")
            regime_df = df.filter(pl.col(regime_col) == rv)
            if len(regime_df) < 100:
                continue

            ic_mean, ic_ir = ResearchCache.vectorized_score_ic(
                regime_df, score_col, return_col, min_stocks=min_stocks
            )
            if ic_mean != 0.0:
                results[name] = {
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "n_days": len(regime_df["date"].unique()),
                }

        return results

    # ================================================================
    # Utility: Convert to legacy format
    # ================================================================

    def get_ic_results_dict(self) -> Dict[str, Dict]:
        if self._feature_stats is None:
            self.compute_feature_stats()

        results = {}
        for row in self._feature_stats.iter_rows(named=True):
            n_days = row["n_days"]
            results[row["feature"]] = {
                "ic_mean": row["ic_mean"],
                "ic_std": row["ic_std"],
                "ic_ir": row["ic_ir"],
                "n_days": n_days,
                "pos_rate": row["pos_rate"],
                "is_significant": row["is_significant"],
                "t_stat": row["ic_mean"] / (row["ic_std"] / (n_days ** 0.5) + 1e-10) if n_days > 1 else 0.0,
            }
        return results

    def _quality_score_expr(self) -> pl.Expr:
        ic_abs = pl.col("ic_mean").abs()
        ir_abs = pl.col("ic_ir").abs()
        stability = pl.col("ic_stability").fill_null(0.0)
        decay_ratio = pl.col("ic_decay_ratio").fill_null(0.0)
        drift = pl.col("ic_drift").fill_null(0.0)

        ic_score = pl.min_horizontal([ic_abs / 0.05, pl.lit(1.0)])
        ir_score = pl.min_horizontal([ir_abs / 0.5, pl.lit(1.0)])
        decay_score = pl.min_horizontal([pl.max_horizontal([decay_ratio, pl.lit(0.0)]), pl.lit(1.5)]) / 1.5
        drift_penalty = pl.max_horizontal([pl.lit(1.0) - drift / 0.5, pl.lit(0.0)])

        return (
            ic_score * 0.25
            + ir_score * 0.20
            + stability * 0.25
            + decay_score * 0.15
            + drift_penalty * 0.15
        )

    # ================================================================
    # Persistence
    # ================================================================

    def save(self, path: str = None):
        if path is None:
            path = str(PathGuard.get_project_root() / "storage" / "research")

        PathGuard.ensure_dir(PathGuard.get_project_root() / "storage" / "research")

        if self._daily_ic is not None:
            PathGuard.write_parquet(self._daily_ic, f"{path}/daily_ic.parquet")
            logger.info(f"  Saved daily_ic.parquet: {len(self._daily_ic):,} rows")

        if self._feature_stats is not None:
            PathGuard.write_parquet(self._feature_stats, f"{path}/feature_stats.parquet")

        if self._regime_map is not None:
            PathGuard.write_parquet(self._regime_map, f"{path}/regime_map.parquet")

    def load(self, path: str = None) -> bool:
        if path is None:
            path = str(PathGuard.get_project_root() / "storage" / "research")

        try:
            ic_path = f"{path}/daily_ic.parquet"
            stats_path = f"{path}/feature_stats.parquet"
            regime_path = f"{path}/regime_map.parquet"

            if PathGuard.exists(ic_path):
                self._daily_ic = pl.scan_parquet(ic_path).collect(streaming=True)
                logger.info(f"  Loaded daily_ic.parquet: {len(self._daily_ic):,} rows")
            if PathGuard.exists(stats_path):
                self._feature_stats = pl.scan_parquet(stats_path).collect(streaming=True)
            if PathGuard.exists(regime_path):
                self._regime_map = pl.scan_parquet(regime_path).collect(streaming=True)
            return self._daily_ic is not None
        except Exception as e:
            logger.warning(f"Failed to load research cache: {e}")
            return False
