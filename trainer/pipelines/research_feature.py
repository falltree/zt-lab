import gc
import time
from datetime import date

import numpy as np
import polars as pl

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.loader import load_cs, aggregate_min60_yearly, build_training_table
from trainer.features.feature_builder import FeatureBuilder
from trainer.regime.regime_features import RegimeFeatures
from trainer.research.research_cache import ResearchCache
from trainer.audit.alpha_survival import AlphaSurvival
from trainer.audit.feature_drift import FeatureDrift
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("research_feature", "trainhub")

IC_RETURN_COL = "excess_return_5d"


@PipelineRegistry.register("research_feature", layer="research", description="Research mode: IC analysis, alpha survival, feature drift, no production model")
class ResearchFeaturePipeline(BasePipeline):
    name = "research_feature"
    layer = "research"
    description = "Research mode: IC analysis, alpha survival, feature drift, no production model"

    def validate_prerequisites(self) -> bool:
        if not MemoryManager.check_available("research", required_gb=1.5):
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()

            logger.info("=" * 80)
            logger.info("Pipeline: research_feature (Alpha Research Phase)")
            logger.info("  Goal: Find STABLE features, not more features")
            logger.info("  Output: Alpha Survival Report + Feature Drift Report")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()
            research = ResearchCache()

            logger.info("\n[1/5] Loading data...")
            daily_cs = load_cs("daily", start_date="2018-01-01")
            if daily_cs is None:
                logger.error("Failed to load daily CS")
                return False

            min60_agg = aggregate_min60_yearly()
            train_df = build_training_table(daily_cs, min60_agg)
            del daily_cs, min60_agg
            gc.collect()

            logger.info("\n[2/5] Label + Feature engineering...")
            from trainer.model.label_engineering import LabelEngineering
            label_eng = LabelEngineering(close_col="close")
            train_df = label_eng.build_all_labels(train_df)
            train_df = train_df.filter(pl.col("future_return_5d").is_not_null())

            feature_builder = FeatureBuilder()
            feature_builder.build_streaming(train_df)
            all_features = feature_builder.get_all_feature_cols()

            regime_feat = RegimeFeatures()
            train_df = regime_feat.build(train_df)

            regime_map = train_df.group_by("date").agg([
                pl.col("regime_trend").first().alias("regime_trend"),
                pl.col("regime_vol").first().alias("regime_vol"),
                pl.col("regime_liquidity").first().alias("regime_liquidity"),
            ])
            research.set_regime_map(regime_map)

            logger.info("\n[3/5] Computing Daily IC Matrix...")
            ic_return_col = IC_RETURN_COL if IC_RETURN_COL in train_df.columns else "future_return"

            feature_store = feature_builder.get_store()
            daily_ic_df = research.compute_daily_ic_matrix_streaming(
                train_df.select(["symbol", "date", ic_return_col]),
                feature_store,
                all_features,
                return_col=ic_return_col,
                n_sample_dates=120,
            )

            feature_stats = research.compute_feature_stats()
            n_sig = feature_stats.filter(pl.col("is_significant")).height
            logger.info(f"  Feature stats: {len(feature_stats)} features, {n_sig} significant")

            regime_ic = research.compute_regime_ic("regime_trend")
            if not regime_ic.is_empty():
                self._print_regime_ic_summary(regime_ic)

            ic_decay = research.compute_ic_decay(n_buckets=4)
            if not ic_decay.is_empty():
                self._print_ic_decay(ic_decay)

            feature_audit = research.compute_feature_audit()
            if not feature_audit.is_empty():
                logger.info(f"\n  Feature Audit (top 20 by quality score):")
                for row in feature_audit.head(20).iter_rows(named=True):
                    feat = row.get("feature", "?")
                    ic = row.get("ic_mean", 0)
                    ir = row.get("ic_ir", 0)
                    qs = row.get("quality_score", 0)
                    logger.info(f"    {feat:<30} IC={ic:>7.4f} IR={ir:>7.4f} QS={qs:>7.4f}")

            logger.info("\n[4/5] Alpha Survival Analysis...")
            alpha_survival = AlphaSurvival(
                n_buckets=6,
                min_half_life=20,
                min_monthly_stability=0.5,
                min_regime_consistency=0.4,
            )
            survival_df = alpha_survival.analyze(
                daily_ic=daily_ic_df,
                regime_map=regime_map,
                feature_cols=all_features,
            )

            if not survival_df.is_empty():
                production_features = alpha_survival.filter_production_ready(
                    survival_df, min_survival_score=0.45
                )
                logger.info(f"  Production-ready features: {len(production_features)}")

                report = alpha_survival.get_survival_report(survival_df)
                report_path = PathGuard.get_project_root() / "storage" / "research" / "alpha_survival_report.txt"
                PathGuard.ensure_dir(report_path.parent)
                PathGuard.write_bytes(report_path, report.encode("utf-8"))
                logger.info(f"  Survival report saved to {report_path}")
            else:
                logger.warning("  Alpha survival analysis produced no results")

            logger.info("\n[5/5] Feature Drift Detection...")
            feature_drift = FeatureDrift(
                n_buckets=4,
                drift_threshold=0.5,
                psi_threshold=0.25,
            )

            selected_features = all_features
            if not survival_df.is_empty():
                strong_features = survival_df.filter(
                    pl.col("survival_class").is_in(["strong", "moderate"])
                )["feature"].to_list()
                if len(strong_features) > 20:
                    selected_features = strong_features

            drift_df = feature_drift.detect(
                df=train_df,
                feature_cols=selected_features,
            )

            if not drift_df.is_empty():
                stable_features = feature_drift.filter_stable_features(drift_df)
                logger.info(f"  Drift-stable features: {len(stable_features)}")
            else:
                logger.warning("  Feature drift detection produced no results")

            research.save()
            logger.info("  Research cache saved")

            self._print_final_summary(feature_stats, survival_df, drift_df, n_sig)

            elapsed = time.time() - t0
            logger.info(f"\nPipeline research_feature completed in {elapsed:.1f}s")
            logger.info("  NO production model trained (research only)")
            return True

    @staticmethod
    def _print_regime_ic_summary(regime_ic: pl.DataFrame):
        print("\n  Regime IC Summary:")
        regimes = regime_ic["regime"].unique().to_list()
        header = f"  {'Feature':<30}"
        for r in regimes:
            header += f" {r:>10}"
        print(header)
        print("  " + "-" * len(header))
        features = regime_ic["feature"].unique().to_list()[:15]
        for feat in features:
            row = f"  {feat:<30}"
            for r in regimes:
                match = regime_ic.filter((pl.col("feature") == feat) & (pl.col("regime") == r))
                if len(match) > 0:
                    ic = match["ic_mean"][0]
                    row += f" {ic:>10.4f}"
                else:
                    row += f" {'N/A':>10}"
            print(row)

    @staticmethod
    def _print_ic_decay(ic_decay: pl.DataFrame):
        print("\n  IC Decay (time buckets):")
        bucket_cols = [c for c in ic_decay.columns if c.startswith("ic_bucket_")]
        header = f"  {'Feature':<30}"
        for c in bucket_cols:
            header += f" {c:>12}"
        print(header)
        print("  " + "-" * len(header))
        for row in ic_decay.head(15).iter_rows(named=True):
            line = f"  {row['feature']:<30}"
            for c in bucket_cols:
                val = row.get(c, None)
                if val is not None:
                    line += f" {val:>12.4f}"
                else:
                    line += f" {'N/A':>12}"
            print(line)

    @staticmethod
    def _print_final_summary(feature_stats, survival_df, drift_df, n_sig):
        print("\n" + "=" * 80)
        print("RESEARCH SUMMARY")
        print("=" * 80)

        if not feature_stats.is_empty():
            total = len(feature_stats)
            print(f"\n  Total features analyzed: {total}")
            print(f"  Significant (|IC|>=0.01, |IR|>=0.3): {n_sig}")

            by_family = {}
            for row in feature_stats.iter_rows(named=True):
                feat = row["feature"]
                if feat.startswith("m60_"):
                    family = "m60_intraday"
                elif feat.startswith("csa_"):
                    family = "cs_alpha"
                elif feat.startswith("cs_"):
                    family = "cross_sectional"
                elif feat.startswith("decay_"):
                    family = "decay"
                elif feat.startswith("ev_") or feat.startswith("sig_") or feat.startswith("fresh_") or feat.startswith("combo_"):
                    family = "event_signal"
                elif feat.startswith("inter_"):
                    family = "interaction"
                elif feat.startswith("regime_") or feat.startswith("mkt_"):
                    family = "regime"
                else:
                    family = "raw_factor"
                if family not in by_family:
                    by_family[family] = {"count": 0, "sig": 0, "ic_mean": []}
                by_family[family]["count"] += 1
                if row.get("is_significant", False):
                    by_family[family]["sig"] += 1
                by_family[family]["ic_mean"].append(abs(row.get("ic_mean", 0)))

            print(f"\n  Family Breakdown:")
            for family, stats in sorted(by_family.items(), key=lambda x: -x[1]["sig"]):
                avg_ic = np.mean(stats["ic_mean"]) if stats["ic_mean"] else 0
                print(f"    {family:<20} count={stats['count']:3d}  significant={stats['sig']:3d}  avg|IC|={avg_ic:.4f}")

        if not survival_df.is_empty():
            print(f"\n  Alpha Survival:")
            for cls in ["strong", "moderate", "weak", "dead"]:
                n = len(survival_df.filter(pl.col("survival_class") == cls))
                print(f"    {cls:>10}: {n}")

        if not drift_df.is_empty():
            print(f"\n  Feature Drift:")
            for cls in ["stable", "moderate", "severe"]:
                n = len(drift_df.filter(pl.col("drift_class") == cls))
                print(f"    {cls:>10}: {n}")

        print("\n" + "=" * 80)
