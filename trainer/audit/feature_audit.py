import gc
import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.features.feature_store import FeatureStore
from trainer.research.research_cache import ResearchCache
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("feature_audit", "trainhub")


class FeatureAudit:

    def audit_from_cache(
        self,
        research: ResearchCache,
        model_importance: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Dict]:
        logger.info("=" * 60)
        logger.info("Feature Audit (from ResearchCache - NO feature data scanning)")
        logger.info("=" * 60)

        audit_df = research.compute_feature_audit()
        if audit_df.is_empty():
            logger.warning("Feature audit produced empty results")
            return {}

        report = {}
        for row in audit_df.iter_rows(named=True):
            feat = row["feature"]
            feat_report = {
                "ic_mean": row.get("ic_mean", 0),
                "ic_ir": row.get("ic_ir", 0),
                "ic_significant": row.get("is_significant", False),
                "ic_stability": row.get("ic_stability", 0),
                "ic_decay": row.get("ic_decay_ratio", 0),
                "ic_drift": row.get("ic_drift", 0),
                "drift_direction": row.get("drift_direction", "unknown"),
                "quality_score": row.get("quality_score", 0),
            }
            if model_importance:
                feat_report["model_importance"] = model_importance.get(feat, 0)
            feat_report["null_rate"] = 0.0
            report[feat] = feat_report

        logger.info(f"Feature audit from cache: {len(report)} features")
        return report

    def audit(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        ic_results: Dict[str, Dict],
        model_importance: Optional[Dict[str, float]] = None,
        return_col: str = "future_return",
    ) -> Dict[str, Dict]:
        logger.info("=" * 60)
        logger.info(f"Feature Audit ({len(feature_cols)} features, feature-by-feature)")
        logger.info("=" * 60)

        valid_cols = [f for f in feature_cols if f in df.columns]
        if not valid_cols:
            return {}

        null_rates = {f: float(df[f].null_count() / len(df)) for f in valid_cols}

        logger.info("  Computing IC stability + decay (feature-by-feature)...")
        stability_map, decay_map = self._compute_ic_metrics_single(df, valid_cols, return_col)

        logger.info("  Computing feature drift...")
        drift_map = self._batch_drift(df, valid_cols)

        report = {}
        for feat in valid_cols:
            feat_report = {}
            ic_stats = ic_results.get(feat, {})
            feat_report["ic_mean"] = ic_stats.get("ic_mean", 0)
            feat_report["ic_ir"] = ic_stats.get("ic_ir", 0)
            feat_report["ic_significant"] = ic_stats.get("is_significant", False)
            if model_importance:
                feat_report["model_importance"] = model_importance.get(feat, 0)
            feat_report["null_rate"] = null_rates.get(feat, 0)
            feat_report["ic_stability"] = stability_map.get(feat, 0.0)
            feat_report["ic_decay"] = decay_map.get(feat, 0.0)
            feat_report["feature_drift"] = drift_map.get(feat, 0.0)
            feat_report["quality_score"] = self._compute_quality_score(feat_report)
            report[feat] = feat_report

        logger.info(f"Feature audit completed: {len(report)} features")
        return report

    def audit_streaming(
        self,
        feature_store: FeatureStore,
        base_df: pl.DataFrame,
        feature_cols: List[str],
        ic_results: Dict[str, Dict],
        model_importance: Optional[Dict[str, float]] = None,
        return_col: str = "future_return",
    ) -> Dict[str, Dict]:
        logger.info("=" * 60)
        logger.info(f"Streaming Feature Audit ({len(feature_cols)} features)")
        logger.info("=" * 60)

        manifest = feature_store.get_manifest()
        if manifest is None:
            logger.error("Feature store manifest not found")
            return {}

        ret_vals = base_df[return_col].to_numpy()
        dates = base_df["date"].to_list()
        unique_dates = sorted(set(dates))
        n_dates = len(unique_dates)
        date_idx = {d: i for i, d in enumerate(unique_dates)}
        date_indices = np.array([date_idx.get(d, -1) for d in dates], dtype=np.int32)

        ret_ranked = np.zeros_like(ret_vals, dtype=np.float64)
        for i in range(n_dates):
            mask = date_indices == i
            if mask.sum() < 50:
                continue
            ret_ranked[mask] = np.argsort(np.argsort(ret_vals[mask]))

        split_size = n_dates // 4
        split_date_indices = []
        for s in range(4):
            start = s * split_size
            end = (s + 1) * split_size if s < 3 else n_dates
            split_date_indices.append((start, end))

        report = {}
        processed = 0
        for feat in feature_cols:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) == 0:
                continue

            group_name = matches["group"][0]
            group_df = feature_store.load_group(group_name, columns=[feat])

            if group_df is None or feat not in group_df.columns:
                continue

            f_vals = group_df[feat].to_numpy()

            ics = []
            for start, end in split_date_indices:
                split_mask = (date_indices >= start) & (date_indices < end)
                if split_mask.sum() < 30:
                    continue
                f_split = f_vals[split_mask]
                r_split = ret_ranked[split_mask]
                valid_mask = np.isfinite(f_split) & np.isfinite(r_split)
                if valid_mask.sum() < 30:
                    continue
                f_rank = np.argsort(np.argsort(f_split[valid_mask])).astype(np.float64)
                r_rank = r_split[valid_mask]
                corr = np.corrcoef(f_rank, r_rank)[0, 1]
                if not np.isnan(corr):
                    ics.append(corr)

            del group_df, f_vals

            stability = 0.0
            decay = 0.0
            if len(ics) >= 2:
                mean_ic = np.mean(ics)
                same_sign = sum(1 for ic in ics if np.sign(ic) == np.sign(mean_ic))
                stability = same_sign / len(ics)
                if abs(ics[0]) > 1e-6:
                    decay = ics[-1] / ics[0]

            ic_stats = ic_results.get(feat, {})
            feat_report = {
                "ic_mean": ic_stats.get("ic_mean", 0),
                "ic_ir": ic_stats.get("ic_ir", 0),
                "ic_significant": ic_stats.get("is_significant", False),
                "null_rate": 0.0,
                "ic_stability": stability,
                "ic_decay": decay,
                "feature_drift": 0.0,
            }
            if model_importance:
                feat_report["model_importance"] = model_importance.get(feat, 0)
            feat_report["quality_score"] = self._compute_quality_score(feat_report)
            report[feat] = feat_report

            processed += 1
            if processed % 50 == 0:
                gc.collect()
                MemoryManager.log_status(f"Audit progress {processed}/{len(feature_cols)}")

        logger.info(f"Streaming audit completed: {len(report)} features")
        return report

    def _compute_ic_metrics_single(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        return_col: str,
        n_splits: int = 4,
    ) -> tuple:
        if return_col not in df.columns:
            return {f: 0.0 for f in feature_cols}, {f: 0.0 for f in feature_cols}

        dates = df["date"].unique().sort().to_list()
        n_dates = len(dates)
        if n_dates < 40:
            return {f: 0.0 for f in feature_cols}, {f: 0.0 for f in feature_cols}

        date_idx_map = {d: i for i, d in enumerate(dates)}
        date_indices = np.array([date_idx_map.get(d, -1) for d in df["date"].to_list()], dtype=np.int32)

        ret_vals = df[return_col].to_numpy()
        ret_ranked = np.zeros_like(ret_vals, dtype=np.float64)
        for i in range(n_dates):
            mask = date_indices == i
            if mask.sum() < 50:
                continue
            ret_ranked[mask] = np.argsort(np.argsort(ret_vals[mask]))

        split_size = n_dates // n_splits
        stability_map = {}
        decay_map = {}

        for feat in feature_cols:
            f_vals = df[feat].to_numpy()
            ics = []
            for s in range(n_splits):
                start = s * split_size
                end = (s + 1) * split_size if s < n_splits - 1 else n_dates
                split_mask = (date_indices >= start) & (date_indices < end)
                if split_mask.sum() < 30:
                    continue
                f_split = f_vals[split_mask]
                r_split = ret_ranked[split_mask]
                valid_mask = np.isfinite(f_split) & np.isfinite(r_split)
                if valid_mask.sum() < 30:
                    continue
                f_rank = np.argsort(np.argsort(f_split[valid_mask])).astype(np.float64)
                r_rank = r_split[valid_mask]
                corr = np.corrcoef(f_rank, r_rank)[0, 1]
                if not np.isnan(corr):
                    ics.append(corr)

            if len(ics) >= 2:
                mean_ic = np.mean(ics)
                same_sign = sum(1 for ic in ics if np.sign(ic) == np.sign(mean_ic))
                stability_map[feat] = same_sign / len(ics)
            else:
                stability_map[feat] = 0.0

            if len(ics) >= 2 and abs(ics[0]) > 1e-6:
                decay_map[feat] = ics[-1] / ics[0]
            else:
                decay_map[feat] = 0.0

        return stability_map, decay_map

    @staticmethod
    def _batch_drift(df: pl.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
        if "date" not in df.columns:
            return {f: 0.0 for f in feature_cols}

        dates = df["date"].unique().sort().to_list()
        n_dates = len(dates)
        if n_dates < 40:
            return {f: 0.0 for f in feature_cols}

        half = n_dates // 2
        first_half = set(dates[:half])
        second_half = set(dates[half:])

        df1 = df.filter(pl.col("date").is_in(first_half))
        df2 = df.filter(pl.col("date").is_in(second_half))

        drift_map = {}
        for feat in feature_cols:
            mean1 = df1[feat].drop_nulls().mean()
            std1 = df1[feat].drop_nulls().std()
            mean2 = df2[feat].drop_nulls().mean()
            if std1 is None or std1 < 1e-10 or mean1 is None or mean2 is None:
                drift_map[feat] = 0.0
                continue
            drift_map[feat] = abs(float(mean2 - mean1) / float(std1))

        return drift_map

    def print_report(self, report: Dict[str, Dict], top_n: int = 30):
        sorted_feats = sorted(
            report.items(),
            key=lambda x: x[1].get("quality_score", 0),
            reverse=True,
        )

        print("\n" + "=" * 100)
        print(f"{'Feature':<40} {'IC':>8} {'IR':>7} {'Stab':>6} {'Decay':>6} {'Drift':>6} {'Null%':>6} {'Score':>7}")
        print("-" * 100)

        for feat, stats in sorted_feats[:top_n]:
            ic = stats.get("ic_mean", 0)
            ir = stats.get("ic_ir", 0)
            stab = stats.get("ic_stability", 0)
            decay = stats.get("ic_decay", 0)
            drift = stats.get("feature_drift", 0)
            null_r = stats.get("null_rate", 0)
            score = stats.get("quality_score", 0)
            print(f"{feat:<40} {ic:>8.4f} {ir:>7.3f} {stab:>6.2f} {decay:>6.3f} {drift:>6.3f} {null_r:>5.1%} {score:>7.3f}")

        print("=" * 100)

        n_high = sum(1 for s in report.values() if s.get("quality_score", 0) > 0.5)
        n_medium = sum(1 for s in report.values() if 0.2 < s.get("quality_score", 0) <= 0.5)
        n_low = sum(1 for s in report.values() if s.get("quality_score", 0) <= 0.2)
        print(f"\nQuality distribution: High={n_high}, Medium={n_medium}, Low={n_low}")

    def save_report(self, report: Dict[str, Dict], path_suffix: str = "latest"):
        rows = []
        for feat, stats in report.items():
            rows.append({
                "feature": feat,
                "ic_mean": stats.get("ic_mean", 0),
                "ic_ir": stats.get("ic_ir", 0),
                "ic_stability": stats.get("ic_stability", 0),
                "ic_decay": stats.get("ic_decay", 0),
                "feature_drift": stats.get("feature_drift", 0),
                "null_rate": stats.get("null_rate", 0),
                "quality_score": stats.get("quality_score", 0),
            })

        if rows:
            audit_df = pl.DataFrame(rows)
            output_path = PathGuard.get_model_path("production", f"feature_audit_{path_suffix}.parquet")
            PathGuard.ensure_dir(output_path.parent)
            PathGuard.write_parquet(audit_df, output_path)
            logger.info(f"Feature audit saved to {output_path}")

    @staticmethod
    def _compute_quality_score(stats: Dict) -> float:
        ic_abs = abs(stats.get("ic_mean", 0))
        ir_abs = abs(stats.get("ic_ir", 0))
        stability = stats.get("ic_stability", 0)
        decay = stats.get("ic_decay", 0)
        drift = stats.get("feature_drift", 0)
        null_rate = stats.get("null_rate", 0)

        ic_score = min(ic_abs / 0.05, 1.0)
        ir_score = min(ir_abs / 0.5, 1.0)
        stab_score = stability
        decay_score = max(0, min(decay, 1.5)) / 1.5
        drift_penalty = max(0, 1.0 - drift / 0.5)
        null_penalty = max(0, 1.0 - null_rate * 5)

        quality = (
            ic_score * 0.25
            + ir_score * 0.20
            + stab_score * 0.25
            + decay_score * 0.15
            + drift_penalty * 0.10
            + null_penalty * 0.05
        )

        return round(quality, 3)
