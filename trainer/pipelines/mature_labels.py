import time
from datetime import date

import polars as pl

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.production.label_maturation import LabelMaturation

logger = Logger.get_logger("mature_labels", "trainhub")


@PipelineRegistry.register("mature_labels", layer="production",
                           description="T+5 label maturation: detect matured prediction dates → compute labels")
class MatureLabelsPipeline(BasePipeline):
    name = "mature_labels"
    layer = "production"
    description = "T+5 label maturation: detect matured prediction dates → compute labels"

    def validate_prerequisites(self) -> bool:
        snapshot_dir = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
        if not snapshot_dir.exists():
            logger.error("No prediction snapshots found. Run 'trainhub production' first.")
            return False

        snapshots = list(snapshot_dir.glob("*.parquet"))
        if not snapshots:
            logger.error("No prediction snapshots found. Run 'trainhub production' first.")
            return False

        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()

            logger.info("=" * 80)
            logger.info("Pipeline: mature_labels (T+5 Label Maturation)")
            logger.info("  Detect matured prediction dates → compute realized labels")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            maturation = LabelMaturation()

            logger.info("\n[1/3] Scanning for matured prediction dates...")
            matured_dates = maturation.scan_matured_dates()
            unmatured_dates = maturation.find_unmatured_dates()
            logger.info(f"  Matured dates (T+10+): {len(matured_dates)}")
            if matured_dates:
                logger.info(f"    Range: {matured_dates[0]} ~ {matured_dates[-1]}")
            logger.info(f"  Unmatured dates (within T+10): {len(unmatured_dates)}")
            if unmatured_dates:
                logger.info(f"    Range: {unmatured_dates[0]} ~ {unmatured_dates[-1]}")

            logger.info("\n[2/3] Processing matured labels...")
            n_labeled = maturation.process_all_matured()

            logger.info("\n[3/3] Summary...")
            labeled_df = maturation.load_matured_labels()
            if labeled_df is not None and not labeled_df.is_empty():
                logger.info(f"  Total matured samples: {len(labeled_df):,}")
                dates = sorted(labeled_df["date"].unique().to_list())
                logger.info(f"  Date range: {dates[0]} ~ {dates[-1]}")

                if "excess_return_5d" in labeled_df.columns:
                    ic_approx = labeled_df.select(
                        pl.corr("score", "excess_return_5d").alias("ic")
                    )
                    ic_val = ic_approx["ic"][0] if len(ic_approx) > 0 else 0
                    logger.info(f"  Approximate IC (score vs excess_return_5d): {ic_val:.4f}")

                    pos_rate = (labeled_df["excess_return_5d"] > 0).mean()
                    logger.info(f"  Positive excess return rate: {pos_rate:.2%}")
            else:
                logger.info("  No matured labels available yet")

            elapsed = time.time() - t0
            StateManager.set_last_update("mature_labels", date.today().isoformat())
            StateManager.save()
            logger.info(f"\nPipeline mature_labels completed in {elapsed:.1f}s")
            return True
