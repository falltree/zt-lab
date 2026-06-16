import gc
import time
from datetime import date

import polars as pl

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.loader import load_cs, aggregate_min60_yearly, build_training_table
from trainer.features.feature_builder import FeatureBuilder
from trainer.features.feature_groups import FeatureGroups
from trainer.allocation.family_allocator import FamilyAllocator
from trainer.features.feature_normalization import FeatureNormalization
from trainer.model.rank_label import RankLabel
from trainer.model.label_engineering import LabelEngineering
from trainer.model.walkforward import WalkForward
from trainer.regime.regime_features import RegimeFeatures
from trainer.research.research_cache import ResearchCache
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("validate_walkforward", "trainhub")

IC_RETURN_COL = "excess_return_5d"


@PipelineRegistry.register("validate_walkforward", layer="validation", description="Rolling WalkForward validation: 3yr train → 1yr test rolling windows")
class ValidateWalkforwardPipeline(BasePipeline):
    name = "validate_walkforward"
    layer = "validation"
    description = "Rolling WalkForward validation: 3yr train → 1yr test rolling windows"

    def __init__(self):
        self.train_months = 36
        self.test_months = 12
        self.step_months = 12
        self.time_decay_halflife = 90

    def validate_prerequisites(self) -> bool:
        if not MemoryManager.check_available("walkforward", required_gb=2.0):
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()
            if kwargs.get("train_months"):
                self.train_months = kwargs["train_months"]
            if kwargs.get("test_months"):
                self.test_months = kwargs["test_months"]
            if kwargs.get("step_months"):
                self.step_months = kwargs["step_months"]

            logger.info("=" * 80)
            logger.info("Pipeline: validate_walkforward (rolling validation)")
            logger.info(f"  Config: train={self.train_months}m, test={self.test_months}m, step={self.step_months}m")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            logger.info("\n[1/5] Loading data...")
            daily_cs = load_cs("daily", start_date="2018-01-01")
            if daily_cs is None:
                logger.error("Failed to load daily CS")
                return False
            logger.info(f"  Daily CS: {len(daily_cs):,} records")

            min60_agg = aggregate_min60_yearly()
            train_df = build_training_table(daily_cs, min60_agg)
            del daily_cs, min60_agg
            gc.collect()

            logger.info("\n[2/5] Label + Feature engineering...")
            label_eng = LabelEngineering(close_col="close")
            train_df = label_eng.build_all_labels(train_df)
            train_df = train_df.filter(pl.col("future_return_5d").is_not_null())

            feature_builder = FeatureBuilder()
            feature_builder.build_streaming(train_df)
            all_features = feature_builder.get_all_feature_cols()

            logger.info("\n[3/5] Regime + Feature selection...")
            regime_feat = RegimeFeatures()
            if regime_feat.load_model():
                train_df = regime_feat.predict_regime(train_df)
            else:
                train_df = regime_feat.build(train_df)
                regime_feat.save_model()

            regime_cols = regime_feat.get_regime_columns(train_df)
            regime_feature_cols = [c for c in regime_cols if c not in all_features and c not in {"regime_trend", "regime_vol"}]
            all_features.extend(regime_feature_cols)

            research = ResearchCache()
            ic_return_col = IC_RETURN_COL if IC_RETURN_COL in train_df.columns else "future_return"
            feature_store = feature_builder.get_store()
            research.compute_daily_ic_matrix_streaming(
                train_df.select(["symbol", "date", ic_return_col]),
                feature_store,
                all_features,
                return_col=ic_return_col,
                n_sample_dates=60,
            )
            ic_results = research.get_ic_results_dict()

            feature_grouper = FeatureGroups()
            family_features = feature_grouper.build_groups_from_manifest(all_features)
            family_allocator = FamilyAllocator(total_budget=100)
            selected_features, _ = family_allocator.allocate(family_features, ic_results)
            logger.info(f"  Selected features: {len(selected_features)}")

            logger.info("\n[4/5] Normalization...")
            feature_df = feature_store.load_features(selected_features)
            if feature_df is not None:
                train_df = train_df.join(feature_df, on=["symbol", "date"], how="left")
                del feature_df
                gc.collect()

            normalizer = FeatureNormalization()
            train_df = normalizer.normalize(train_df, selected_features, method="cs_winsorize_zscore")

            if "label_rank_bin" not in train_df.columns:
                rank_label = RankLabel()
                train_df = rank_label.build(train_df)

            logger.info("\n[5/5] Running Rolling WalkForward...")
            wf = WalkForward(
                train_months=self.train_months,
                test_months=self.test_months,
                step_months=self.step_months,
                regime_col="regime_trend",
                label_col="label_rank_bin",
                return_col=IC_RETURN_COL,
                time_decay_halflife=self.time_decay_halflife,
            )
            wf.run(train_df, feature_cols=selected_features)

            elapsed = time.time() - t0
            logger.info(f"\nPipeline validate_walkforward completed in {elapsed:.1f}s")
            return True
