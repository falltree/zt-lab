import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger

logger = Logger.get_logger("feature_drift", "trainhub")


class FeatureDrift:

    def __init__(self, n_buckets: int = 4, drift_threshold: float = 0.5,
                 psi_threshold: float = 0.25):
        self.n_buckets = n_buckets
        self.drift_threshold = drift_threshold
        self.psi_threshold = psi_threshold

    def detect(self, df: pl.DataFrame, feature_cols: List[str],
               date_col: str = "date") -> pl.DataFrame:
        if df.is_empty() or not feature_cols:
            logger.error("Empty DataFrame or no features")
            return pl.DataFrame()

        logger.info(f"Feature Drift Detection: {len(feature_cols)} features")

        dates = df[date_col].unique().sort()
        n_dates = len(dates)

        if n_dates < 60:
            logger.warning(f"Too few dates ({n_dates}) for drift detection")
            return pl.DataFrame()

        split_idx = int(n_dates * 0.5)
        first_half_end = dates[split_idx]
        second_half_start = dates[split_idx + 1] if split_idx + 1 < n_dates else dates[split_idx]

        df_first = df.filter(pl.col(date_col) <= first_half_end)
        df_second = df.filter(pl.col(date_col) >= second_half_start)

        logger.info(f"  First half: {len(df_first):,} rows (up to {first_half_end})")
        logger.info(f"  Second half: {len(df_second):,} rows (from {second_half_start})")

        results = []
        for feat in feature_cols:
            if feat not in df.columns:
                continue

            drift_metrics = self._compute_drift_single(df_first, df_second, feat)
            drift_metrics["feature"] = feat
            results.append(drift_metrics)

        if not results:
            return pl.DataFrame()

        result_df = pl.DataFrame(results)
        result_df = self._classify_drift(result_df)

        self._log_summary(result_df)

        return result_df

    def detect_streaming(self, feature_store, feature_cols: List[str],
                          df_base: pl.DataFrame, date_col: str = "date") -> pl.DataFrame:
        dates = df_base[date_col].unique().sort()
        n_dates = len(dates)

        if n_dates < 60:
            return pl.DataFrame()

        split_idx = int(n_dates * 0.5)
        first_half_end = dates[split_idx]

        df_first = df_base.filter(pl.col(date_col) <= first_half_end)
        df_second = df_base.filter(pl.col(date_col) > first_half_end)

        results = []
        for group_name in feature_store.get_groups():
            group_df = feature_store.load_group(group_name)
            if group_df is None:
                continue

            group_features = [c for c in group_df.columns if c in feature_cols]
            if not group_features:
                continue

            group_first = df_first.select([date_col, "symbol"]).join(
                group_df, on=["symbol", date_col], how="left"
            )
            group_second = df_second.select([date_col, "symbol"]).join(
                group_df, on=["symbol", date_col], how="left"
            )

            for feat in group_features:
                drift_metrics = self._compute_drift_single(group_first, group_second, feat)
                drift_metrics["feature"] = feat
                results.append(drift_metrics)

            del group_df, group_first, group_second

        if not results:
            return pl.DataFrame()

        result_df = pl.DataFrame(results)
        result_df = self._classify_drift(result_df)
        self._log_summary(result_df)
        return result_df

    def _compute_drift_single(self, df_first: pl.DataFrame, df_second: pl.DataFrame,
                               feat: str) -> Dict:
        result = {}

        first_vals = df_first[feat].drop_nulls().to_numpy()
        second_vals = df_second[feat].drop_nulls().to_numpy()

        if len(first_vals) < 100 or len(second_vals) < 100:
            result["mean_shift"] = 0.0
            result["std_shift"] = 0.0
            result["psi"] = 0.0
            result["ks_stat"] = 0.0
            result["quantile_drift"] = 0.0
            return result

        first_mean = np.mean(first_vals)
        second_mean = np.mean(second_vals)
        first_std = np.std(first_vals) + 1e-10

        result["mean_shift"] = abs(second_mean - first_mean) / first_std

        first_std_val = np.std(first_vals)
        second_std_val = np.std(second_vals)
        result["std_shift"] = abs(second_std_val - first_std_val) / (first_std_val + 1e-10)

        psi = self._compute_psi(first_vals, second_vals)
        result["psi"] = psi

        ks_stat = self._compute_ks(first_vals, second_vals)
        result["ks_stat"] = ks_stat

        q_drift = self._compute_quantile_drift(first_vals, second_vals)
        result["quantile_drift"] = q_drift

        return result

    def _compute_psi(self, first: np.ndarray, second: np.ndarray,
                      n_bins: int = 10) -> float:
        try:
            combined = np.concatenate([first, second])
            bins = np.percentile(combined, np.linspace(0, 100, n_bins + 1))
            bins = np.unique(bins)

            if len(bins) < 3:
                return 0.0

            first_hist, _ = np.histogram(first, bins=bins)
            second_hist, _ = np.histogram(second, bins=bins)

            first_pct = first_hist / (len(first) + 1e-10)
            second_pct = second_hist / (len(second) + 1e-10)

            first_pct = np.clip(first_pct, 1e-6, None)
            second_pct = np.clip(second_pct, 1e-6, None)

            psi = np.sum((second_pct - first_pct) * np.log(second_pct / first_pct))
            return float(psi)
        except Exception:
            return 0.0

    def _compute_ks(self, first: np.ndarray, second: np.ndarray) -> float:
        try:
            n1 = len(first)
            n2 = len(second)

            combined = np.sort(np.concatenate([first, second]))
            first_sorted = np.sort(first)
            second_sorted = np.sort(second)

            cdf1 = np.searchsorted(first_sorted, combined, side='right') / n1
            cdf2 = np.searchsorted(second_sorted, combined, side='right') / n2

            ks_stat = float(np.max(np.abs(cdf1 - cdf2)))
            return ks_stat
        except Exception:
            return 0.0

    def _compute_quantile_drift(self, first: np.ndarray, second: np.ndarray) -> float:
        try:
            q_points = [0.25, 0.5, 0.75]
            first_qs = np.percentile(first, [q * 100 for q in q_points])
            second_qs = np.percentile(second, [q * 100 for q in q_points])

            first_iqr = first_qs[2] - first_qs[0] + 1e-10
            drift = np.mean(np.abs(second_qs - first_qs)) / first_iqr
            return float(drift)
        except Exception:
            return 0.0

    def _classify_drift(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.with_columns(
            pl.when(
                (pl.col("psi") >= self.psi_threshold) |
                (pl.col("mean_shift") >= self.drift_threshold) |
                (pl.col("ks_stat") >= 0.3)
            )
            .then(pl.lit("severe"))
            .when(
                (pl.col("psi") >= self.psi_threshold * 0.5) |
                (pl.col("mean_shift") >= self.drift_threshold * 0.5) |
                (pl.col("ks_stat") >= 0.15)
            )
            .then(pl.lit("moderate"))
            .otherwise(pl.lit("stable"))
            .alias("drift_class")
        )
        return df

    def _log_summary(self, df: pl.DataFrame):
        if df.is_empty():
            return

        total = len(df)
        class_counts = df.group_by("drift_class").agg(pl.len().alias("n")).sort("n", descending=True)

        logger.info(f"\n  Feature Drift Summary ({total} features):")
        for row in class_counts.iter_rows(named=True):
            pct = row["n"] / total * 100
            logger.info(f"    {row['drift_class']:>10s}: {row['n']:3d} ({pct:5.1f}%)")

        severe = df.filter(pl.col("drift_class") == "severe").sort("psi", descending=True)
        if not severe.is_empty():
            logger.info(f"\n  Severe Drift Features:")
            for row in severe.head(10).iter_rows(named=True):
                feat = row["feature"]
                psi = row["psi"]
                ms = row["mean_shift"]
                ks = row["ks_stat"]
                logger.info(f"    {feat:<30} PSI={psi:.4f} mean_shift={ms:.3f} KS={ks:.3f}")

    def filter_stable_features(self, drift_df: pl.DataFrame,
                                max_psi: float = 0.25,
                                max_mean_shift: float = 0.5) -> List[str]:
        if drift_df.is_empty():
            return []

        stable = drift_df.filter(
            (pl.col("psi") < max_psi) &
            (pl.col("mean_shift") < max_mean_shift) &
            (pl.col("drift_class") != "severe")
        )

        features = stable["feature"].to_list()
        logger.info(f"  Stable features: {len(features)}/{len(drift_df)}")
        return features
