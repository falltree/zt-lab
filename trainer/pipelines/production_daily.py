import gc
import json
import time
from datetime import date
from typing import Dict

import polars as pl
import numpy as np

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.production.live_ic_monitor import LiveICMonitor
from trainer.production.prediction_stability import PredictionStability
from trainer.production.portfolio_builder import PortfolioBuilder
from trainer.audit.feature_drift import FeatureDrift
from trainer.loader import load_cs
from trainer.utils.memory_manager import MemoryManager
from engines.universe.symbol_name_map import SymbolNameMap

logger = Logger.get_logger("production_daily", "trainhub")


@PipelineRegistry.register("production_daily", layer="production",
                           description="Daily production: predict → stability filter → portfolio → live IC → drift check")
class ProductionDailyPipeline(BasePipeline):
    name = "production_daily"
    layer = "production"
    description = "Daily production: predict → stability filter → portfolio → live IC → drift check"

    def validate_prerequisites(self) -> bool:
        daily_model_path = PathGuard.get_model_path("production", "daily_model.txt")
        if not daily_model_path.exists():
            logger.error("No production model found. Run 'trainhub train strict' first.")
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()

            logger.info("=" * 80)
            logger.info("Pipeline: production_daily (full production cycle)")
            logger.info("  Step 1: Predict latest")
            logger.info("  Step 2: Prediction stability filter")
            logger.info("  Step 3: Portfolio construction")
            logger.info("  Step 4: Record prediction")
            logger.info("  Step 5: Update realized returns")
            logger.info("  Step 6: Live IC monitor")
            logger.info("  Step 7: Feature drift check")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            logger.info("\n[Step 1/7] Running predict_latest...")
            predict_pipeline = PipelineRegistry.get("predict_latest")
            if predict_pipeline is None:
                logger.error("predict_latest pipeline not available")
                return False

            success = predict_pipeline.run()
            if not success:
                logger.error("Prediction failed")
                return False

            top20 = self._load_latest_prediction()
            if top20.is_empty():
                logger.error("No prediction to process")
                return False

            latest_date = str(top20["date"][0])
            logger.info(f"  Prediction date: {latest_date}, {len(top20)} stocks")

            logger.info("\n[Step 2/7] Prediction stability filter...")
            stability = PredictionStability(min_rank_stability=0.5, lookback_days=5)
            historical_preds = stability.load_historical_predictions(n_days=5)
            if historical_preds:
                top20_stable = stability.filter_stable_predictions(top20, historical_preds, top_n=20)
                top20_stable = stability.compute_stability_scores(top20_stable, historical_preds)
            else:
                top20_stable = top20.with_columns(pl.lit(1.0).alias("stability_score"))
                logger.info("  No historical predictions, skipping stability filter")

            logger.info("\n[Step 3/7] Portfolio construction...")
            cs_df = self._load_latest_cs()
            portfolio_builder = PortfolioBuilder(
                max_industry_pct=0.20,
                min_turnover_amount=5000,
                max_volatility_pct=0.95,
                n_portfolio=20,
            )
            portfolio = portfolio_builder.build(top20_stable, cs_df)
            self._save_portfolio(portfolio, latest_date)

            logger.info("\n[Step 4/7] Recording prediction...")
            monitor = LiveICMonitor()
            regime_info = self._get_regime_info(cs_df, latest_date)
            monitor.record_prediction(latest_date, portfolio, regime_info=regime_info)

            logger.info("\n[Step 5/7] Updating realized returns...")
            if cs_df is not None:
                n_updated = monitor.update_realized_returns(cs_df)
                logger.info(f"  Updated {n_updated} records")

            logger.info("\n[Step 6/7] Live IC monitor...")
            if cs_df is not None:
                ic_result = monitor.compute_live_ic(cs_df)
                if ic_result:
                    logger.info(f"  Live IC: mean={ic_result.get('ic_mean', 0):.4f}, "
                                f"IR={ic_result.get('ic_ir', 0):.2f}, "
                                f"pos_rate={ic_result.get('pos_rate', 0):.2f}")
                    if "recent_ic_mean" in ic_result:
                        recent_ic = ic_result["recent_ic_mean"]
                        if recent_ic < 0.01:
                            logger.warning(f"  ⚠️ Recent IC dangerously low: {recent_ic:.4f}")
                        elif recent_ic < 0.03:
                            logger.warning(f"  ⚠️ Recent IC below target: {recent_ic:.4f}")
                        else:
                            logger.info(f"  ✅ Recent IC healthy: {recent_ic:.4f}")

            logger.info("\n[Step 7/7] Feature drift check...")
            self._check_feature_drift(cs_df)

            report = monitor.generate_report(cs_df)
            report_path = PathGuard.get_project_root() / "storage" / "live_monitor" / "report.txt"
            PathGuard.ensure_dir(report_path.parent)
            PathGuard.write_bytes(report_path, report.encode("utf-8"))
            logger.info(f"  Report saved to {report_path}")

            elapsed = time.time() - t0
            StateManager.set_last_update("production_daily", date.today().isoformat())
            StateManager.save()
            logger.info(f"\nPipeline production_daily completed in {elapsed:.1f}s")
            return True

    # ================================================================
    # Helpers
    # ================================================================

    def _load_latest_prediction(self) -> pl.DataFrame:
        pred_dir = PathGuard.get_project_root() / "storage" / "predictions"
        if not pred_dir.exists():
            return pl.DataFrame()

        date_dirs = sorted([d for d in pred_dir.iterdir() if d.is_dir()], reverse=True)
        for d_dir in date_dirs:
            top20_path = d_dir / "top20.parquet"
            if top20_path.exists():
                try:
                    return PathGuard.read_parquet(top20_path)
                except Exception:
                    continue

        return pl.DataFrame()

    def _load_latest_cs(self) -> pl.DataFrame:
        try:
            cs_df = load_cs("daily", start_date="2026-01-01")
            if cs_df is not None:
                logger.info(f"  Loaded CS data: {len(cs_df):,} rows")
            return cs_df
        except Exception as e:
            logger.warning(f"  Failed to load CS for portfolio/drift: {e}")
            return None

    def _save_portfolio(self, portfolio: pl.DataFrame, pred_date: str):
        portfolio = SymbolNameMap.join_names(portfolio)

        portfolio_path = PathGuard.get_predictions_path(pred_date, "portfolio.parquet")
        PathGuard.write_parquet(portfolio, portfolio_path)
        logger.info(f"  Portfolio saved to {portfolio_path}")

        has_name = "name" in portfolio.columns
        logger.info(f"\n  Final Portfolio ({pred_date}):")
        for i, row in enumerate(portfolio.iter_rows(named=True)):
            sym = row.get("symbol", "?")
            name = row.get("name", "") if has_name else ""
            score = row.get("score", 0)
            stab = row.get("stability_score", 1.0)
            weight = row.get("weight", 0)
            logger.info(f"    {i + 1:>2}. {sym:<10} {name:<8s} score={score:.4f}  stability={stab:.2f}  weight={weight:.3f}")

    def _get_regime_info(self, cs_df: pl.DataFrame, latest_date: str) -> Dict:
        if cs_df is None:
            return {}

        regime_info = {}
        try:
            latest = cs_df.filter(pl.col("date") == latest_date)
            if "regime_trend" in latest.columns:
                regime_counts = latest.group_by("regime_trend").len()
                for row in regime_counts.iter_rows(named=True):
                    regime_info[f"regime_{row['regime_trend']}"] = row["len"]
        except Exception:
            pass

        weights_path = PathGuard.get_project_root() / "storage" / "models" / "regime" / "regime_weights.json"
        if weights_path.exists():
            try:
                regime_info["weights"] = json.loads(PathGuard.read_bytes(weights_path).decode("utf-8"))
            except Exception:
                pass

        return regime_info

    def _check_feature_drift(self, cs_df: pl.DataFrame):
        if cs_df is None:
            logger.info("  No CS data for drift check")
            return

        try:
            model_meta_path = PathGuard.get_model_path("production", "daily_model.meta.json")
            if not PathGuard.exists(model_meta_path):
                logger.info("  No model metadata for drift check")
                return

            import json
            meta = json.loads(PathGuard.read_bytes(model_meta_path).decode("utf-8"))
            feature_cols = meta.get("feature_cols", [])

            if not feature_cols:
                return

            available_features = [f for f in feature_cols if f in cs_df.columns]
            if len(available_features) < 5:
                logger.info(f"  Only {len(available_features)} features available for drift check")
                return

            drift_detector = FeatureDrift()
            drift_df = drift_detector.detect(cs_df, available_features)

            if not drift_df.is_empty():
                n_severe = drift_df.filter(pl.col("drift_class") == "severe").height
                n_moderate = drift_df.filter(pl.col("drift_class") == "moderate").height
                n_stable = drift_df.filter(pl.col("drift_class") == "stable").height
                logger.info(f"  Feature drift: {n_severe} severe, {n_moderate} moderate, {n_stable} stable")

                if n_severe > len(available_features) * 0.3:
                    logger.warning(f"  ⚠️ High drift ratio: {n_severe}/{len(available_features)} features severely drifted")
            else:
                logger.info("  Drift detection returned no results")

        except Exception as e:
            logger.warning(f"  Feature drift check failed: {e}")
