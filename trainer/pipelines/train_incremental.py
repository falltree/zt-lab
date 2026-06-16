import gc
import json
import time
from datetime import date, timedelta

import polars as pl
import numpy as np

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.production.label_maturation import LabelMaturation
from trainer.model.lgb_ranker import LGBRanker
from trainer.alpha.signal_generator import SignalGenerator
from trainer.features.feature_builder import FeatureBuilder
from trainer.features.feature_normalization import FeatureNormalization
from trainer.regime.regime_features import RegimeFeatures
from trainer.loader import load_cs_latest, build_training_table
from trainer.model.label_engineering import LabelEngineering
from trainer.model.rank_label import RankLabel
from trainer.research.research_cache import ResearchCache
from trainer.features.feature_groups import FeatureGroups
from trainer.allocation.family_allocator import FamilyAllocator
from engines.universe.symbol_name_map import SymbolNameMap

logger = Logger.get_logger("train_incremental", "trainhub")

INCREMENTAL_CONFIG = {
    "daily_weight": 0.60,
    "hybrid_weight": 0.40,
    "feature_budget": 150,
    "fallback_days": 60,
    "warm_start_rounds": 50,
    "warm_start_lr": 0.005,
}


@PipelineRegistry.register("train_incremental", layer="production",
                           description="Incremental retrain: matured labels → warm start update")
class TrainIncrementalPipeline(BasePipeline):
    name = "train_incremental"
    layer = "production"
    description = "Incremental retrain: matured labels → warm start update"

    def __init__(self):
        self.cfg = INCREMENTAL_CONFIG.copy()

    def validate_prerequisites(self) -> bool:
        daily_model_path = PathGuard.get_model_path("production", "daily_model.txt")
        if not daily_model_path.exists():
            logger.error("No production model found. Run 'trainhub train default' first.")
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()
            if kwargs.get("config"):
                self.cfg.update(kwargs["config"])

            logger.info("=" * 80)
            logger.info("Pipeline: train_incremental (T+5 matured labels → warm start)")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            maturation = LabelMaturation()
            matured_labels = maturation.load_matured_labels()

            if matured_labels is None or matured_labels.is_empty():
                logger.info("No matured labels available, running maturation first...")
                n_labeled = maturation.process_all_matured()
                if n_labeled == 0:
                    logger.warning("No matured labels could be generated. Using fallback CS-based training.")
                    return self._fallback_training()
                matured_labels = maturation.load_matured_labels()

            if matured_labels is None or matured_labels.is_empty():
                return self._fallback_training()

            logger.info(f"\n[1/4] Loaded matured labels: {len(matured_labels):,} samples")
            label_dates = sorted(matured_labels["date"].unique().to_list())
            logger.info(f"  Date range: {label_dates[0]} ~ {label_dates[-1]}")

            if "label_rank_bin" not in matured_labels.columns:
                logger.info("  Computing rank labels from matured labels...")
                if "excess_return_5d" in matured_labels.columns:
                    n_bins = 5
                    matured_labels = matured_labels.with_columns(
                        pl.col("excess_return_5d")
                        .qcut(n_bins, labels=[str(i) for i in range(n_bins)], allow_duplicates=True)
                        .over("date")
                        .cast(pl.Int32)
                        .alias("label_rank_bin")
                    )
                else:
                    logger.error("No excess_return_5d in matured labels, cannot compute rank_bin")
                    return self._fallback_training()

            logger.info("\n[2/4] Loading features for matured dates...")
            research = ResearchCache()
            load_ok = research.load()
            if not load_ok:
                logger.warning("No research cache, using fallback training")
                return self._fallback_training()

            feature_builder = FeatureBuilder()
            min_date = min(label_dates)
            n_days = max(180, (date.today() - min_date).days + 60)
            daily_cs = load_cs_latest("daily", n_days=n_days)
            if daily_cs is None:
                logger.error("Failed to load daily CS")
                return False

            if "close" not in daily_cs.columns:
                daily_cs = build_training_table(daily_cs, min60_agg=None)
            else:
                daily_cs = daily_cs.sort(["symbol", "date"])

            regime_feat = RegimeFeatures()
            if regime_feat.load_model():
                daily_cs = regime_feat.predict_regime(daily_cs)
            else:
                daily_cs = regime_feat.build(daily_cs)

            feature_builder.build_streaming(daily_cs)
            feature_store = feature_builder.get_store()

            ic_results = research.get_ic_results_dict()
            all_features = feature_builder.get_all_feature_cols()
            feature_grouper = FeatureGroups()
            family_features = feature_grouper.build_groups_from_manifest(all_features)
            feature_budget = self.cfg.get("feature_budget", 150)
            family_allocator = FamilyAllocator(total_budget=feature_budget)
            selected_features, _ = family_allocator.allocate(family_features, ic_results)

            feature_df = feature_store.load_features(selected_features)
            if feature_df is not None:
                daily_cs = daily_cs.join(feature_df, on=["symbol", "date"], how="left")
                del feature_df
                gc.collect()

            normalizer = FeatureNormalization()
            daily_cs = normalizer.normalize(daily_cs, selected_features, method="cs_winsorize_zscore")

            matured_with_features = matured_labels.join(
                daily_cs.select(["symbol", "date"] + selected_features),
                on=["symbol", "date"],
                how="inner"
            )
            del daily_cs
            gc.collect()

            valid = matured_with_features.filter(
                pl.col("label_rank_bin").is_not_null()
                & pl.all_horizontal([pl.col(f).is_not_null() for f in selected_features[:5]])
            )
            logger.info(f"  Valid incremental samples: {len(valid):,}")

            if len(valid) < 100:
                logger.warning(f"Too few valid samples ({len(valid)}), using fallback")
                return self._fallback_training()

            logger.info("\n[3/4] Warm start update from production model...")
            selected_daily_features = [f for f in selected_features if not f.startswith("m60_")]

            daily_ranker = LGBRanker(label_col="label_rank_bin")
            daily_ranker.load_model("production", "daily_model.txt")
            init_model = daily_ranker.model

            X_inc = valid.select(selected_daily_features).fill_null(0).to_numpy()
            y_inc = valid.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
            inc_groups = valid.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()

            warm_start_rounds = self.cfg.get("warm_start_rounds", 50)
            warm_start_lr = self.cfg.get("warm_start_lr", 0.005)

            daily_ranker.fit_from_arrays(
                X_inc, y_inc, inc_groups, selected_daily_features,
                init_model=init_model,
                num_boost_round=warm_start_rounds,
                learning_rate=warm_start_lr,
            )
            daily_ranker.save_model("production", "daily_model.txt")
            logger.info(f"  Daily model warm-start updated with {len(valid):,} matured samples "
                        f"(rounds={warm_start_rounds}, lr={warm_start_lr})")

            logger.info("\n[4/4] Generating latest predictions...")
            predict_pipeline = PipelineRegistry.get("predict_latest")
            if predict_pipeline is not None:
                predict_pipeline.run()

            elapsed = time.time() - t0
            StateManager.set_last_update("incremental", date.today().isoformat())
            StateManager.save()
            logger.info(f"\nPipeline train_incremental completed in {elapsed:.1f}s")
            return True

    def _fallback_training(self) -> bool:
        logger.info("\n--- Fallback: CS-based incremental training (no matured labels) ---")

        inc_days = INCREMENTAL_CONFIG["fallback_days"]
        daily_cs = load_cs_latest("daily", n_days=inc_days + 120)
        if daily_cs is None:
            logger.error("Failed to load daily CS for fallback")
            return False

        min60_agg = None
        try:
            from trainer.loader import aggregate_min60_yearly
            min60_agg = aggregate_min60_yearly()
        except Exception:
            pass

        train_df = build_training_table(daily_cs, min60_agg)
        del daily_cs, min60_agg
        gc.collect()

        cutoff_date = train_df["date"].max() - timedelta(days=inc_days)
        train_df = train_df.filter(pl.col("date") >= cutoff_date)

        label_eng = LabelEngineering(close_col="close")
        train_df = label_eng.build_all_labels(train_df)
        train_df = train_df.filter(pl.col("future_return_5d").is_not_null())

        feature_builder = FeatureBuilder()
        feature_builder.build_streaming(train_df)
        all_features = feature_builder.get_all_feature_cols()

        research = ResearchCache()
        load_ok = research.load()
        if not load_ok:
            logger.error("No research cache for fallback training")
            return False

        feature_grouper = FeatureGroups()
        family_features = feature_grouper.build_groups_from_manifest(all_features)
        ic_results = research.get_ic_results_dict()
        feature_budget = self.cfg.get("feature_budget", 150)
        family_allocator = FamilyAllocator(total_budget=feature_budget)
        selected_features, _ = family_allocator.allocate(family_features, ic_results)

        feature_store = feature_builder.get_store()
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

        selected_daily_features = [f for f in selected_features if not f.startswith("m60_")]

        daily_ranker = LGBRanker(label_col="label_rank_bin")
        daily_ranker.load_model("production", "daily_model.txt")
        init_model = daily_ranker.model

        X_inc = train_df.select(selected_daily_features).fill_null(0).to_numpy()
        y_inc = train_df.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
        inc_groups = train_df.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()

        warm_start_rounds = self.cfg.get("warm_start_rounds", 50)
        warm_start_lr = self.cfg.get("warm_start_lr", 0.005)

        daily_ranker.fit_from_arrays(
            X_inc, y_inc, inc_groups, selected_daily_features,
            init_model=init_model,
            num_boost_round=warm_start_rounds,
            learning_rate=warm_start_lr,
        )
        daily_ranker.save_model("production", "daily_model.txt")
        logger.info(f"  Daily model warm-start updated (fallback) with {len(train_df):,} samples "
                    f"(rounds={warm_start_rounds}, lr={warm_start_lr})")

        predict_pipeline = PipelineRegistry.get("predict_latest")
        if predict_pipeline is not None:
            predict_pipeline.run()

        StateManager.set_last_update("incremental", date.today().isoformat())
        StateManager.save()
        return True
