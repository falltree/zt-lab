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
from trainer.model.walkforward import WalkForward
from trainer.model.online_learning import OnlineLearning
from trainer.research.research_cache import ResearchCache
from trainer.alpha.signal_generator import SignalGenerator
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("train_default", "trainhub")

IC_RETURN_COL = "excess_return_5d"

DEFAULT_CONFIG = {
    "daily_start": "2018-01-01",
    "use_streaming": True,
    "use_time_decay": True,
    "daily_weight": 0.60,
    "hybrid_weight": 0.40,
    "time_decay_halflife": 90,
    "wf_train_months": 18,
    "wf_test_months": 3,
    "wf_step_months": 1,
    "ic_sample_dates": 60,
    "feature_budget": 150,
}


@PipelineRegistry.register("train_default", layer="validation", description="Default training: 5yr data, full feature selection, full walkforward")
class TrainDefaultPipeline(BasePipeline):
    name = "train_default"
    layer = "validation"
    description = "Default training: 5yr data, full feature selection, full walkforward"

    def __init__(self):
        self.cfg = DEFAULT_CONFIG.copy()

    def validate_prerequisites(self) -> bool:
        if not MemoryManager.check_available("train_default", required_gb=2.0):
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()
            if kwargs.get("config"):
                self.cfg.update(kwargs["config"])

            logger.info("=" * 80)
            logger.info("Pipeline: train_default (5-layer architecture)")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()
            research = ResearchCache()

            df = self._load_data()
            if df is None:
                return False

            df = self._build_labels(df)
            df = self._build_features(df)
            df, all_features, daily_features, m60_features = self._build_regime(df, research)

            selected_features, selected_daily, selected_m60 = self._research_layer(
                df, all_features, daily_features, m60_features, research
            )

            df = self._assemble_normalize(df, selected_features)

            self._model_layer(df, selected_features, selected_daily, selected_m60)

            elapsed = time.time() - t0
            StateManager.set_last_update("trainhub", date.today().isoformat())
            StateManager.save()
            logger.info(f"\n{'='*80}")
            logger.info(f"Pipeline train_default completed in {elapsed:.1f}s")
            logger.info(f"{'='*80}")
            return True

    def _load_data(self):
        logger.info(f"\n{'='*60}")
        logger.info("LAYER 1: Data Layer")
        logger.info(f"{'='*60}")

        logger.info("\n[1/12] Loading & aggregating data...")
        min60_agg = aggregate_min60_yearly()
        if min60_agg is not None:
            logger.info(f"  Min60 aggregated: {len(min60_agg):,} rows")

        daily_cs = load_cs("daily", start_date=self.cfg["daily_start"])
        if daily_cs is None:
            logger.error("Failed to load daily CS")
            return None
        logger.info(f"  Daily CS: {len(daily_cs):,} records ({daily_cs['date'].min()} ~ {daily_cs['date'].max()})")

        train_df = build_training_table(daily_cs, min60_agg)
        del daily_cs, min60_agg
        gc.collect()
        logger.info(f"  Training table: {len(train_df):,} rows, {len(train_df.columns)} cols")
        MemoryManager.log_status("after data layer")
        return train_df

    def _build_labels(self, df):
        logger.info(f"\n{'='*60}")
        logger.info("LAYER 2: Feature Layer")
        logger.info(f"{'='*60}")

        logger.info("\n[2/12] Label engineering...")
        label_eng = LabelEngineering(close_col="close")
        df = label_eng.build_all_labels(df)
        df = df.filter(pl.col("future_return_5d").is_not_null())
        logger.info(f"  After labels: {len(df):,} rows, {len(df.columns)} cols")
        return df

    def _build_features(self, df):
        logger.info("\n[3/12] Building features (streaming)...")
        feature_builder = FeatureBuilder()
        feature_builder.build_streaming(df)
        all_features = feature_builder.get_all_feature_cols()

        feature_classes = classify_features_by_availability(all_features)
        daily_features = feature_classes["daily"]
        m60_features = feature_classes["m60"]
        logger.info(f"  Total: {len(all_features)} (daily: {len(daily_features)}, m60: {len(m60_features)})")

        self._feature_builder = feature_builder
        self._all_features = all_features
        self._daily_features = daily_features
        self._m60_features = m60_features
        return df

    def _build_regime(self, df, research):
        logger.info("\n[4/12] Regime features (GMM clustering + microstructure)...")
        regime_feat = RegimeFeatures()
        df = regime_feat.build(df)
        regime_feat.save_model()
        regime_cols = regime_feat.get_regime_columns(df)

        all_features = self._all_features
        daily_features = self._daily_features
        m60_features = self._m60_features

        regime_feature_cols = [c for c in regime_cols if c not in all_features and c not in {"regime_trend", "regime_vol"}]
        all_features.extend(regime_feature_cols)
        daily_features.extend(regime_feature_cols)

        if regime_feature_cols:
            feature_store = self._feature_builder.get_store()
            regime_group_df = df.select(["symbol", "date"] + regime_feature_cols)
            feature_store.save_group("regime_features", regime_group_df)
            feature_store.update_manifest("regime_features", regime_group_df)
            self._feature_builder.feature_groups["regime_features"] = regime_feature_cols
            del regime_group_df
            gc.collect()
            logger.info(f"  Regime features saved to store: {len(regime_feature_cols)} features")

        research.set_regime_map(
            df.group_by("date").agg(
                pl.col("regime_trend").first().alias("regime_trend")
            )
        )

        MemoryManager.log_status("after feature layer")
        return df, all_features, daily_features, m60_features

    def _research_layer(self, df, all_features, daily_features, m60_features, research):
        logger.info(f"\n{'='*60}")
        logger.info("LAYER 3: Research Layer (Daily IC Matrix)")
        logger.info(f"{'='*60}")

        ic_return_col = IC_RETURN_COL if IC_RETURN_COL in df.columns else "future_return"
        logger.info(f"  IC target: {ic_return_col} (== training target source)")

        logger.info(f"\n[5/12] Computing Daily IC Matrix (sample={self.cfg['ic_sample_dates']} dates)...")
        if self.cfg.get("use_streaming"):
            feature_store = self._feature_builder.get_store()
            daily_ic_df = research.compute_daily_ic_matrix_streaming(
                df.select(["symbol", "date", ic_return_col]),
                feature_store,
                all_features,
                return_col=ic_return_col,
                n_sample_dates=self.cfg["ic_sample_dates"],
            )
        else:
            daily_ic_df = research.compute_daily_ic_matrix(
                df, all_features, return_col=ic_return_col, n_sample_dates=self.cfg["ic_sample_dates"]
            )

        logger.info("\n[6/12] Research analytics (all from daily_ic_matrix)...")
        feature_stats = research.compute_feature_stats()
        n_sig = feature_stats.filter(pl.col("is_significant")).height
        logger.info(f"  Feature stats: {len(feature_stats)} features, {n_sig} significant")

        regime_ic = research.compute_regime_ic("regime_trend")
        if not regime_ic.is_empty():
            self._print_regime_ic_summary(regime_ic)

        ic_decay = research.compute_ic_decay(n_buckets=4)
        if not ic_decay.is_empty():
            self._print_ic_decay(ic_decay)

        ic_results = research.get_ic_results_dict()

        logger.info("\n[7/12] Alpha allocation (from research cache)...")
        feature_grouper = FeatureGroups()
        family_features = feature_grouper.build_groups_from_manifest(all_features)

        feature_budget = self.cfg.get("feature_budget", 150)
        family_allocator = FamilyAllocator(total_budget=feature_budget)
        selected_features, allocation_report = family_allocator.allocate(
            family_features, ic_results
        )

        selected_daily = [f for f in selected_features if f in daily_features]
        selected_m60 = [f for f in selected_features if f in m60_features]
        logger.info(f"  Selected: {len(selected_features)} (daily: {len(selected_daily)}, m60: {len(selected_m60)})")

        logger.info("\n[8/12] Leakage check...")
        leakage_check = LeakageCheck()
        leakage_issues = leakage_check.check_dataframe(df, selected_features)
        total_leakage = sum(len(v) for v in leakage_issues.values())
        if total_leakage > 0:
            for category, cols in leakage_issues.items():
                if cols:
                    selected_features = [f for f in selected_features if f not in cols]
            selected_daily = [f for f in selected_daily if f in selected_features]
            selected_m60 = [f for f in selected_m60 if f in selected_features]
            logger.info(f"  After leakage removal: {len(selected_features)}")
        else:
            logger.info("  No leakage issues")

        research.save()
        logger.info("  Research cache saved")

        return selected_features, selected_daily, selected_m60

    def _assemble_normalize(self, df, selected_features):
        logger.info(f"\n{'='*60}")
        logger.info("LAYER 4: Assemble & Normalize")
        logger.info(f"{'='*60}")

        logger.info("\n[9/12] Assembling training matrix...")
        if self.cfg.get("use_streaming"):
            feature_store = self._feature_builder.get_store()
            feature_df = feature_store.load_features(selected_features)
            if feature_df is not None:
                df = df.join(feature_df, on=["symbol", "date"], how="left")
                del feature_df
                gc.collect()

        normalizer = FeatureNormalization()
        df = normalizer.normalize(df, selected_features, method="cs_winsorize_zscore")

        if "label_rank_bin" not in df.columns:
            rank_label = RankLabel()
            df = rank_label.build(df)

        if self.cfg.get("use_time_decay", True):
            online_learn = OnlineLearning(
                recent_weight=1.0,
                decay_halflife_days=self.cfg.get("time_decay_halflife", 90),
            )
            df = online_learn.compute_sample_weights(df)
            logger.info(f"  Time-decay applied (halflife={self.cfg.get('time_decay_halflife', 90)}d)")

        MemoryManager.log_status("after normalize")
        return df

    def _model_layer(self, df, selected_features, selected_daily, selected_m60):
        logger.info(f"\n{'='*60}")
        logger.info("LAYER 5: Model Layer")
        logger.info(f"{'='*60}")

        logger.info("\n[10/12] Training models...")
        all_dates = sorted(df["date"].unique().to_list())
        n_dates = len(all_dates)
        split_idx = int(n_dates * 0.8)
        split_date = all_dates[split_idx]

        latest_date = df["date"].max()
        latest_df = df.filter(pl.col("date") == latest_date)

        model_cols = (
            ["symbol", "date", "regime_trend", "label_rank_bin", IC_RETURN_COL]
            + selected_features
        )
        model_cols = [c for c in model_cols if c in df.columns]
        slim_df = df.select(model_cols)
        del df
        gc.collect()
        MemoryManager.log_status("after slim select")

        train_set = slim_df.filter(pl.col("date") < split_date)
        valid_set = slim_df.filter(pl.col("date") >= split_date)
        del slim_df
        logger.info(f"  Split at {split_date}: train={len(train_set):,}, valid={len(valid_set):,}")

        train_regime_dist = self._regime_distribution(train_set)
        valid_regime_dist = self._regime_distribution(valid_set)
        logger.info(f"  Train regime: {train_regime_dist}")
        logger.info(f"  Valid regime: {valid_regime_dist}")

        all_predictions = {}

        logger.info("\n  [A] Daily Long-term Model...")
        daily_ranker = LGBRanker(label_col="label_rank_bin")

        X_train = train_set.select(selected_daily).fill_null(0).to_numpy()
        y_train = train_set.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
        train_groups = train_set.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()

        X_valid = valid_set.select(selected_daily).fill_null(0).to_numpy()
        y_valid = valid_set.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
        valid_groups = valid_set.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()

        daily_ranker.fit_from_arrays(
            X_train, y_train, train_groups, selected_daily,
            X_valid=X_valid, y_valid=y_valid, valid_groups=valid_groups,
        )
        del X_train, y_train, X_valid, y_valid
        daily_ranker.save_model("production", "daily_model.txt")
        best_iter = daily_ranker.model.best_iteration if hasattr(daily_ranker.model, 'best_iteration') else 'N/A'
        logger.info(f"  Daily model: {len(selected_daily)} features, best_iter={best_iter}")

        daily_pred = daily_ranker.predict(latest_df)
        all_predictions["daily"] = daily_pred["score"].to_numpy()
        del daily_ranker, daily_pred
        gc.collect()
        MemoryManager.log_status("after daily model")

        logger.info("\n  [B] Hybrid Short-term Model...")
        from datetime import date as date_cls
        m60_since = date_cls.fromisoformat(M60_AVAILABLE_SINCE)
        hybrid_train = train_set.filter(pl.col("date") >= m60_since)
        hybrid_valid = valid_set.filter(pl.col("date") >= m60_since)

        if len(hybrid_train) > 1000:
            hybrid_ranker = LGBRanker(label_col="label_rank_bin")

            Xh_train = hybrid_train.select(selected_features).fill_null(0).to_numpy()
            yh_train = hybrid_train.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
            hybrid_train_groups = hybrid_train.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()
            del hybrid_train

            Xh_valid = yh_valid = hybrid_valid_groups = None
            if len(hybrid_valid) >= 200:
                Xh_valid = hybrid_valid.select(selected_features).fill_null(0).to_numpy()
                yh_valid = hybrid_valid.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
                hybrid_valid_groups = hybrid_valid.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()
            del hybrid_valid
            gc.collect()

            hybrid_ranker.fit_from_arrays(
                Xh_train, yh_train, hybrid_train_groups, selected_features,
                X_valid=Xh_valid, y_valid=yh_valid, valid_groups=hybrid_valid_groups,
            )
            del Xh_train, yh_train, Xh_valid, yh_valid
            hybrid_ranker.save_model("production", "hybrid_model.txt")
            best_iter_h = hybrid_ranker.model.best_iteration if hasattr(hybrid_ranker.model, 'best_iteration') else 'N/A'
            logger.info(f"  Hybrid model: {len(selected_features)} features, best_iter={best_iter_h}")
            hybrid_pred = hybrid_ranker.predict(latest_df)
            all_predictions["hybrid"] = hybrid_pred["score"].to_numpy()
            del hybrid_ranker, hybrid_pred
        else:
            logger.warning(f"  Hybrid data too small ({len(hybrid_train)}), using daily")
            all_predictions["hybrid"] = all_predictions["daily"]
            del hybrid_train, hybrid_valid

        gc.collect()

        wf_df = pl.concat([train_set, valid_set])
        del train_set, valid_set
        gc.collect()
        MemoryManager.log_status("after model training")

        logger.info("\n  [C] Dual-phase Ensemble...")
        daily_weight = self.cfg.get("daily_weight", 0.60)
        hybrid_weight = self.cfg.get("hybrid_weight", 0.40)

        if len(all_predictions) >= 2:
            ensemble_score = daily_weight * all_predictions["daily"] + hybrid_weight * all_predictions["hybrid"]
        else:
            ensemble_score = all_predictions.get("daily", all_predictions.get("hybrid", np.zeros(len(latest_df))))

        if "score" in latest_df.columns:
            latest_df = latest_df.drop("score")
        pred_df = latest_df.with_columns(pl.Series("score", ensemble_score))

        logger.info("\n[11/12] WalkForward validation...")
        MemoryManager.log_status("before WalkForward")

        wf = WalkForward(
            train_months=self.cfg.get("wf_train_months", 18),
            test_months=self.cfg.get("wf_test_months", 3),
            step_months=self.cfg.get("wf_step_months", 1),
            regime_col="regime_trend",
            label_col="label_rank_bin",
            return_col=IC_RETURN_COL,
            time_decay_halflife=self.cfg.get("time_decay_halflife", 90),
        )
        wf.run(wf_df, feature_cols=selected_features)
        del wf_df
        gc.collect()

        logger.info("\n[12/12] Predictions & signals...")
        signal_gen = SignalGenerator()
        output_cols = ["symbol", "date", "close"]
        output_cols = [c for c in output_cols if c in pred_df.columns]
        clean_pred = pred_df.select(output_cols).with_columns(pl.Series("score", ensemble_score))
        top20 = signal_gen.generate_top_n(clean_pred, n=20)
        signal_gen.save(top20, str(latest_date))

        self._print_top20(top20, latest_date, daily_weight, hybrid_weight)

    @staticmethod
    def _regime_distribution(df: pl.DataFrame) -> dict:
        if "regime_trend" not in df.columns:
            return {}
        from trainer.regime.regime_features import REGIME_NAMES
        total = len(df)
        dist = {}
        for rv in sorted(df["regime_trend"].drop_nulls().unique().to_list()):
            n = len(df.filter(pl.col("regime_trend") == rv))
            if n > 0:
                name = REGIME_NAMES.get(rv, f"regime_{rv}")
                dist[name] = n / total
        return dist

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
                    if ic is not None:
                        row += f" {ic:>10.4f}"
                    else:
                        row += f" {'N/A':>10}"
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
    def _print_top20(top20: pl.DataFrame, latest_date, daily_weight: float, hybrid_weight: float):
        print("\n" + "=" * 60)
        print(f"Top20 Predictions ({latest_date})")
        print(f"  Daily={daily_weight:.0%}, Hybrid={hybrid_weight:.0%}")
        print("=" * 60)
        if "symbol" in top20.columns:
            for i, row in enumerate(top20.iter_rows(named=True), 1):
                score = row.get("score", 0)
                sym = row.get("symbol", "?")
                print(f"{i:2d}. {sym:>8s}  score={score:.4f}")
