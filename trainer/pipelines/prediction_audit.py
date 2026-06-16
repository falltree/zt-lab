import time
from datetime import date

import polars as pl

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.production.prediction_audit import PredictionAudit

logger = Logger.get_logger("prediction_audit_pipeline", "trainhub")


@PipelineRegistry.register("prediction_audit", layer="production",
                           description="Prediction Audit: track prediction performance lifecycle")
class PredictionAuditPipeline(BasePipeline):
    name = "prediction_audit"
    layer = "production"
    description = "Prediction Audit: track prediction performance lifecycle"

    def validate_prerequisites(self) -> bool:
        snapshot_dir = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
        if not snapshot_dir.exists():
            logger.error("No prediction snapshots found. Run 'trainhub predict_latest' first.")
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()

            logger.info("=" * 80)
            logger.info("Pipeline: prediction_audit (Prediction Lifecycle Audit)")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            audit = PredictionAudit()

            logger.info("\n[1/3] Auditing matured predictions...")
            new_audits = audit.audit_all_matured()

            logger.info(f"  New audits: {len(new_audits)}")

            logger.info("\n[2/3] Summary...")
            audit.print_audit_summary()

            logger.info("\n[3/3] Alpha decay analysis...")
            decay = audit.get_alpha_decay()
            if decay:
                logger.info("  Alpha decay:")
                for k, v in decay.items():
                    if isinstance(v, float):
                        logger.info(f"    {k} = {v:.4f}")

            elapsed = time.time() - t0
            StateManager.set_last_update("prediction_audit", date.today().isoformat())
            StateManager.save()
            logger.info(f"\nPipeline prediction_audit completed in {elapsed:.1f}s")
            return True

