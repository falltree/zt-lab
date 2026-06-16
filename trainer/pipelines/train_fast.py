import gc
import time
from datetime import date

import polars as pl
import numpy as np

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.loader import (
    load_cs, aggregate_min60_yearly, build_training_table,
    classify_features_by_availability, M60_AVAILABLE_SINCE,
)
from trainer.features.feature_builder import FeatureBuilder
from trainer.features.feature_normalization import FeatureNormalization
from trainer.features.feature_groups import FeatureGroups
from trainer.allocation.family_allocator import FamilyAllocator
from trainer.regime.regime_features import RegimeFeatures
from trainer.audit.leakage_check import LeakageCheck
from trainer.model.lgb_ranker import LGBRanker
from trainer.model.rank_label import RankLabel
from trainer.model.label_engineering import LabelEngineering
from trainer.model.online_learning import OnlineLearning
from trainer.research.research_cache import ResearchCache
from trainer.alpha.signal_generator import SignalGenerator
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("train_fast", "trainhub")

IC_RETURN_COL = "excess_return_5d"

FAST_CONFIG = {
    "daily_start": "2024-01-01",
    "use_streaming": True,
    "use_time_decay": True,
    "daily_weight": 0.60,
    "hybrid_weight": 0.40,
    "time_decay_halflife": 60,
    "wf_train_months": 12,
    "wf_test_months": 3,
    "wf_step_months": 3,
    "ic_sample_dates": 60,
    "feature_budget": 100,
}


@PipelineRegistry.register("train_fast", layer="research", description="Fast training: 2yr data, quick IC, quick WF")
class TrainFastPipeline(BasePipeline):
    name = "train_fast"
    layer = "research"
    description = "Fast training: 2yr data, quick IC, quick WF"

    def __init__(self):
        self.cfg = FAST_CONFIG.copy()

    def validate_prerequisites(self) -> bool:
        if not MemoryManager.check_available("train_fast", required_gb=1.5):
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()
            if kwargs.get("config"):
                self.cfg.update(kwargs["config"])

            logger.info("=" * 80)
            logger.info("Pipeline: train_fast (2yr quick mode)")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()
            research = ResearchCache()

            logger.info("\n[1/8] Loading data (2yr)...")
            daily_cs = load_cs("daily", start_date=self.cfg["daily_start"])
            if daily_cs is None:
                logger.error("Failed to load daily CS")
                return False
            logger.info(f"  Daily CS: {len(daily_cs):,} records")

            min60_agg = aggregate_min60_yearly()
            train_df = build_training_table(daily_cs, min60_agg)
            del daily_cs, min60_agg
            gc.collect()

            logger.info("\n[2/8] Label + Feature engineering...")
            label_eng = LabelEngineering(close_col="close")
            train_df = label_eng.build_all_labels(train_df)
            train_df = train_df.filter(pl.col("future_return_5d").is_not_null())

            feature_builder = FeatureBuilder()
            feature_builder.build_streaming(train_df)
            all_features = feature_builder.get_all_feature_cols()

            feature_classes = classify_features_by_availability(all_features)
            daily_features = feature_classes["daily"]
            m60_features = feature_classes["m60"]

            logger.info("\n[3/8] Regime features...")
            regime_feat = RegimeFeatures()
            if regime_feat.load_model():
                train_df = regime_feat.predict_regime(train_df)
            else:
                train_df = regime_feat.build(train_df)
                regime_feat.save_model()

            logger.info("\n[4/8] Quick IC + Feature selection...")
            ic_return_col = IC_RETURN_COL if IC_RETURN_COL in train_df.columns else "future_return"
            feature_store = feature_builder.get_store()
            research.compute_daily_ic_matrix_streaming(
                train_df.select(["symbol", "date", ic_return_col]),
                feature_store,
                all_features,
                return_col=ic_return_col,
                n_sample_dates=self.cfg["ic_sample_dates"],
            )
            ic_results = research.get_ic_results_dict()

            feature_grouper = FeatureGroups()
            family_features = feature_grouper.build_groups_from_manifest(all_features)
            family_allocator = FamilyAllocator(total_budget=self.cfg["feature_budget"])
            selected_features, _ = family_allocator.allocate(family_features, ic_results)
            selected_daily = [f for f in selected_features if f in daily_features]
            selected_m60 = [f for f in selected_features if f in m60_features]
            logger.info(f"  Selected: {len(selected_features)} features")

            logger.info("\n[5/8] Normalize + Label...")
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

            online_learn = OnlineLearning(recent_weight=1.0, decay_halflife_days=self.cfg["time_decay_halflife"])
            train_df = online_learn.compute_sample_weights(train_df)

            logger.info("\n[6/8] Training daily model...")
            all_dates = sorted(train_df["date"].unique().to_list())
            split_idx = int(len(all_dates) * 0.8)
            split_date = all_dates[split_idx]
            latest_date = train_df["date"].max()
            latest_df = train_df.filter(pl.col("date") == latest_date)

            model_cols = ["symbol", "date", "regime_trend", "label_rank_bin", IC_RETURN_COL] + selected_features
            model_cols = [c for c in model_cols if c in train_df.columns]
            slim_df = train_df.select(model_cols)
            del train_df
            gc.collect()

            train_set = slim_df.filter(pl.col("date") < split_date)
            valid_set = slim_df.filter(pl.col("date") >= split_date)
            del slim_df

            daily_ranker = LGBRanker(label_col="label_rank_bin")
            X_train = train_set.select(selected_daily).fill_null(0).to_numpy()
            y_train = train_set.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
            train_groups = train_set.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()
            X_valid = valid_set.select(selected_daily).fill_null(0).to_numpy()
            y_valid = valid_set.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
            valid_groups = valid_set.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()
            daily_ranker.fit_from_arrays(X_train, y_train, train_groups, selected_daily, X_valid=X_valid, y_valid=y_valid, valid_groups=valid_groups)
            del X_train, y_train, X_valid, y_valid
            daily_ranker.save_model("production", "daily_model.txt")

            all_predictions = {}
            daily_pred = daily_ranker.predict(latest_df)
            all_predictions["daily"] = daily_pred["score"].to_numpy()
            del daily_ranker, daily_pred
            gc.collect()

            logger.info("\n[7/8] Quick WalkForward...")
            from trainer.model.walkforward import WalkForward
            wf = WalkForward(
                train_months=self.cfg["wf_train_months"],
                test_months=self.cfg["wf_test_months"],
                step_months=self.cfg["wf_step_months"],
                regime_col="regime_trend",
                label_col="label_rank_bin",
                return_col=IC_RETURN_COL,
                time_decay_halflife=self.cfg["time_decay_halflife"],
            )
            wf_df = pl.concat([train_set, valid_set])
            del train_set, valid_set
            wf.run(wf_df, feature_cols=selected_features)
            del wf_df
            gc.collect()

            logger.info("\n[8/8] Predictions...")
            daily_weight = self.cfg["daily_weight"]
            hybrid_weight = self.cfg["hybrid_weight"]
            ensemble_score = daily_weight * all_predictions["daily"]
            if "hybrid" in all_predictions:
                ensemble_score = daily_weight * all_predictions["daily"] + hybrid_weight * all_predictions["hybrid"]

            signal_gen = SignalGenerator()
            output_cols = [c for c in ["symbol", "date", "close"] if c in latest_df.columns]
            clean_pred = latest_df.select(output_cols).with_columns(pl.Series("score", ensemble_score))
            top20 = signal_gen.generate_top_n(clean_pred, n=20)
            signal_gen.save(top20, str(latest_date))

            elapsed = time.time() - t0
            StateManager.set_last_update("trainhub", date.today().isoformat())
            StateManager.save()
            logger.info(f"\nPipeline train_fast completed in {elapsed:.1f}s")
            return True
