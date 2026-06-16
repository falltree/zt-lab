import gc
import json
import time
from datetime import date, timedelta
from typing import Optional, Dict, List

import polars as pl
import numpy as np

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.loader import load_cs_latest, build_training_table
from trainer.features.feature_builder import FeatureBuilder
from trainer.features.feature_normalization import FeatureNormalization
from trainer.regime.regime_features import RegimeFeatures, REGIME_NAMES
from trainer.model.lgb_ranker import LGBRanker
from trainer.alpha.signal_generator import SignalGenerator
from trainer.utils.memory_manager import MemoryManager
from engines.universe.symbol_name_map import SymbolNameMap

logger = Logger.get_logger("predict_latest", "trainhub")

WARMUP_DAYS = 420

FORBIDDEN_LABEL_COLS = {
    "future_return", "future_return_1d", "future_return_5d",
    "future_return_10d", "future_return_20d",
    "excess_return", "excess_return_1d", "excess_return_5d",
    "excess_return_10d", "excess_return_20d",
    "rank_1d", "rank_1d_pct", "rank_5d", "rank_5d_pct",
    "rank_10d", "rank_10d_pct", "rank_20d", "rank_20d_pct",
    "rank", "rank_pct", "rank_bin_1d", "rank_bin_5d",
    "rank_bin_10d", "rank_bin_20d", "rank_bin",
    "persist_5d", "persist_10d", "persist_20d",
    "label_source", "label_rank_bin", "label_rank", "label_rank_pct",
    "sample_weight",
}

# 新股过滤：上市不足N个交易日
MIN_LISTING_DAYS = 60


@PipelineRegistry.register("predict_latest", layer="production",
                           description="Production Prediction: 9-step pipeline (NO labels, NO training) (strategy-aware)")
class PredictLatestPipeline(BasePipeline):
    name = "predict_latest"
    layer = "production"
    description = "Production Prediction: 9-step pipeline (NO labels, NO training) (strategy-aware)"

    def __init__(self):
        self.strategy = "production"
        self.regime_weights = {}
        self.daily_features = None
        self.hybrid_features = None
        self.model_version = "unknown"

    def validate_prerequisites(self) -> bool:
        daily_model_path = PathGuard.get_model_path(self.strategy, "daily_model.txt")
        hybrid_model_path = PathGuard.get_model_path(self.strategy, "hybrid_model.txt")
        if not daily_model_path.exists() and not hybrid_model_path.exists():
            logger.error(f"No models found for strategy '{self.strategy}'. Run training first.")
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()

            if kwargs.get("strategy"):
                self.strategy = kwargs["strategy"]

            target_date_str = kwargs.get("target_date", None)
            target_date = None
            if target_date_str:
                try:
                    target_date = date.fromisoformat(target_date_str)
                except ValueError:
                    logger.error(f"Invalid date format: {target_date_str}, expected YYYY-MM-DD")
                    return False

            logger.info("=" * 80)
            logger.info(f"Pipeline: predict_latest (strategy={self.strategy}, Production Prediction - 9 Steps)")
            if target_date:
                logger.info(f"  Target date: {target_date} (historical backfill)")
            else:
                logger.info("  Target date: latest available (production mode)")
            logger.info("  INDEPENDENT of training. NO labels. NO retraining.")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            # Step 4: Load production models (must be before Step 2 to know feature list)
            self._step4_load_models()

            # Step 1: Load latest CS data
            cs_df, predict_date = self._step1_load_cs(target_date)
            if cs_df is None:
                return False

            # Step 2: Build features (same pipeline as training)
            daily_feature_df, daily_feature_store = self._step2_build_daily_features(cs_df, predict_date)

            # Step 3: Normalize (production normalization, no re-fit)
            daily_norm_df = self._step3_normalize(daily_feature_df, daily_feature_store,
                                                  self.daily_features, predict_date)

            # Step 5: Predict (daily + hybrid)
            daily_pred_df, hybrid_pred_df = self._step5_predict(
                daily_norm_df, predict_date, cs_df
            )

            # Step 6: Regime blending
            ensemble_df = self._step6_regime_blending(daily_pred_df, hybrid_pred_df,
                                                       daily_feature_df, predict_date)

            # Step 7: Filter (ST / suspended / low liquidity / limit up-down / new stocks)
            filtered_df = self._step7_filter(ensemble_df, cs_df, predict_date)

            # Step 8: Generate Top20 + save outputs
            self._step8_generate_top20(filtered_df, predict_date)

            # Step 9: Prediction Snapshot (for incremental retrain)
            self._step9_save_snapshot(ensemble_df, predict_date)

            elapsed = time.time() - t0
            StateManager.set_last_update("predict", date.today().isoformat())
            StateManager.save()
            logger.info(f"\nPipeline predict_latest completed in {elapsed:.1f}s")
            return True

    # ================================================================
    # Step 1: Load latest CS data
    # ================================================================
    def _step1_load_cs(self, target_date: Optional[date]):
        logger.info("\n" + "=" * 60)
        logger.info("STEP 1: Load latest CS data")
        logger.info("=" * 60)

        daily_cs = load_cs_latest("daily", n_days=WARMUP_DAYS)
        if daily_cs is None:
            logger.error("Failed to load daily CS")
            return None, None

        all_dates = sorted(daily_cs["date"].unique().to_list())
        if target_date:
            if target_date not in all_dates:
                closest = [d for d in all_dates if d <= target_date]
                if closest:
                    predict_date = closest[-1]
                    logger.warning(f"  Target {target_date} not in data, using closest: {predict_date}")
                else:
                    logger.error(f"  No data on or before {target_date}")
                    return None, None
            else:
                predict_date = target_date
        else:
            predict_date = all_dates[-1]

        logger.info(f"  Data range: {all_dates[0]} ~ {all_dates[-1]}")
        logger.info(f"  Predict date: {predict_date}")
        logger.info(f"  Total records: {len(daily_cs):,}")

        if "close" not in daily_cs.columns:
            daily_cs = build_training_table(daily_cs, min60_agg=None)
        else:
            daily_cs = daily_cs.sort(["symbol", "date"])

        # Strip ALL label columns - production prediction MUST NOT depend on labels
        label_cols_present = [c for c in daily_cs.columns if c in FORBIDDEN_LABEL_COLS]
        if label_cols_present:
            daily_cs = daily_cs.drop(label_cols_present)
            logger.info(f"  Stripped {len(label_cols_present)} label columns")

        return daily_cs, predict_date

    # ================================================================
    # Step 2: Build features (same pipeline as training)
    # ================================================================
    def _step2_build_daily_features(self, cs_df: pl.DataFrame, predict_date: date):
        logger.info("\n" + "=" * 60)
        logger.info("STEP 2: Build features (same pipeline as training)")
        logger.info("=" * 60)

        # Regime features (load existing model, do NOT retrain)
        regime_feat = RegimeFeatures()
        if regime_feat.load_model():
            cs_df = regime_feat.predict_regime(cs_df)
            logger.info("  Loaded existing regime model")
        else:
            cs_df = regime_feat.build(cs_df)
            logger.info("  Built regime model (no saved model found)")

        # Feature building - use INDEPENDENT store root for prediction
        predict_store_root = str(PathGuard.get_cache_path() / "features_predict")
        feature_builder = FeatureBuilder(store_root=predict_store_root)
        feature_builder.build_streaming(cs_df)
        feature_store = feature_builder.get_store()

        # Save regime features to store
        regime_cols = regime_feat.get_regime_columns(cs_df)
        regime_feature_cols = [c for c in regime_cols
                               if c not in {"regime_trend", "regime_vol", "regime_liquidity"}]
        if regime_feature_cols:
            regime_save_cols = [c for c in regime_feature_cols if c in cs_df.columns]
            if regime_save_cols:
                regime_df = cs_df.select(["symbol", "date"] + regime_save_cols)
                feature_store.save_group("regime", regime_df)
                feature_store.update_manifest("regime", regime_df)
                del regime_df

        # Extract latest date data (with regime columns for blending)
        regime_id_cols = [c for c in ["regime_trend", "regime_vol", "regime_liquidity"] if c in cs_df.columns]
        latest_df = cs_df.filter(pl.col("date") == predict_date).select(
            ["symbol", "date"] + [c for c in ["close"] if c in cs_df.columns] + regime_id_cols
        )
        logger.info(f"  Latest day: {len(latest_df)} stocks")

        del cs_df
        gc.collect()

        return latest_df, feature_store

    # ================================================================
    # Step 3: Normalize (production normalization, no re-fit)
    # ================================================================
    def _step3_normalize(self, latest_df: pl.DataFrame, feature_store,
                         feature_list: List[str], predict_date: date) -> Optional[pl.DataFrame]:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 3: Normalize features (production, no re-fit)")
        logger.info("=" * 60)

        if not feature_list:
            logger.warning("  No feature list available")
            return None

        # Try loading pre-normalized features first
        norm_features = feature_store.load_normalized_features(feature_list)

        if norm_features is None:
            # Normalize on-the-fly using cs_winsorize_zscore (same as training)
            logger.info("  No pre-normalized features, normalizing on-the-fly...")
            manifest = feature_store.get_manifest()
            if manifest is None:
                logger.error("  No feature manifest available")
                return None

            normalizer = FeatureNormalization()
            group_feats = {}
            for feat in feature_list:
                matches = manifest.filter(pl.col("feature") == feat)
                if len(matches) > 0:
                    group_name = matches["group"][0]
                    group_feats.setdefault(group_name, []).append(feat)

            for group_name, feats in group_feats.items():
                group_df = feature_store.load_group(group_name, columns=feats)
                if group_df is None:
                    continue
                available_feats = [f for f in feats if f in group_df.columns]
                if not available_feats:
                    del group_df
                    continue
                normalized = normalizer.normalize_chunked(group_df, available_feats, method="cs_winsorize_zscore")
                norm_group_name = f"norm_{group_name}"
                feature_store.save_group(norm_group_name, normalized)
                feature_store.update_manifest(norm_group_name, normalized)
                del group_df, normalized
                gc.collect()

            norm_features = feature_store.load_normalized_features(feature_list)

        if norm_features is None:
            logger.error("  Failed to normalize features")
            return None

        # Fill missing features with 0
        missing = [f for f in feature_list if f not in norm_features.columns]
        if missing:
            norm_features = norm_features.with_columns([pl.lit(0.0).alias(c) for c in missing])

        # Extract latest date
        latest_norm = norm_features.filter(pl.col("date") == predict_date)
        del norm_features
        gc.collect()

        # Join with latest_df (has regime columns)
        result = latest_df.join(
            latest_norm.select(["symbol", "date"] + feature_list),
            on=["symbol", "date"], how="left"
        )
        del latest_norm
        gc.collect()

        logger.info(f"  Normalized features: {len(feature_list)} features, {len(result)} stocks")
        return result

    # ================================================================
    # Step 4: Load production models
    # ================================================================
    def _step4_load_models(self):
        logger.info("\n" + "=" * 60)
        logger.info("STEP 4: Load production models")
        logger.info("=" * 60)

        # Load model feature lists
        daily_meta = PathGuard.get_model_path(self.strategy, "daily_model.txt").with_suffix(".meta.json")
        if daily_meta.exists():
            try:
                meta = json.loads(PathGuard.read_bytes(daily_meta).decode("utf-8"))
                self.daily_features = meta.get("feature_cols", None)
                logger.info(f"  Daily model: {len(self.daily_features)} features")
            except Exception:
                pass

        hybrid_meta = PathGuard.get_model_path(self.strategy, "hybrid_model.txt").with_suffix(".meta.json")
        if hybrid_meta.exists():
            try:
                meta = json.loads(PathGuard.read_bytes(hybrid_meta).decode("utf-8"))
                self.hybrid_features = meta.get("feature_cols", None)
                logger.info(f"  Hybrid model: {len(self.hybrid_features)} features")
            except Exception:
                pass

        # Load regime weights - from strategy directory if not production
        if self.strategy != "production":
            weights_path = PathGuard.get_model_path(self.strategy) / "regime_weights.json"
        else:
            weights_path = PathGuard.get_project_root() / "storage" / "models" / "regime" / "regime_weights.json"
        if weights_path.exists():
            try:
                self.regime_weights = json.loads(PathGuard.read_bytes(weights_path).decode("utf-8"))
                logger.info(f"  Regime weights: {len(self.regime_weights)} regimes (from {weights_path.parent.name})")
            except Exception:
                self.regime_weights = {}

        # Model version
        daily_model_path = PathGuard.get_model_path(self.strategy, "daily_model.txt")
        if daily_model_path.exists():
            stat = daily_model_path.stat()
            self.model_version = f"daily_{stat.st_mtime:.0f}"
        hybrid_model_path = PathGuard.get_model_path(self.strategy, "hybrid_model.txt")
        if hybrid_model_path.exists():
            stat = hybrid_model_path.stat()
            self.model_version += f"_hybrid_{stat.st_mtime:.0f}"
        logger.info(f"  Model version: {self.model_version} (strategy={self.strategy})")

    # ================================================================
    # Step 5: Predict (daily + hybrid)
    # ================================================================
    def _step5_predict(self, daily_norm_df: pl.DataFrame, predict_date: date,
                       cs_df: pl.DataFrame):
        logger.info("\n" + "=" * 60)
        logger.info("STEP 5: Predict scores")
        logger.info("=" * 60)

        # --- Daily model prediction ---
        daily_pred_df = None
        if self.daily_features and PathGuard.get_model_path(self.strategy, "daily_model.txt").exists():
            daily_ranker = LGBRanker()
            daily_ranker.load_model(self.strategy, "daily_model.txt")

            predict_input = daily_norm_df
            missing_daily = [f for f in self.daily_features if f not in predict_input.columns]
            if missing_daily:
                logger.info(f"  Filling {len(missing_daily)} missing daily features with 0")
                fill_exprs = [pl.lit(0.0).alias(c) for c in missing_daily]
                predict_input = predict_input.with_columns(fill_exprs)

            daily_pred = daily_ranker.predict(
                predict_input.select(["symbol", "date"] + self.daily_features).fill_null(0)
            )
            daily_pred_df = daily_pred.select(["symbol", "date", "score"]).rename({"score": "daily_score"})
            logger.info(f"  Daily prediction: {len(daily_pred_df)} stocks")
            del daily_ranker, daily_pred
            gc.collect()

        # --- Hybrid model prediction ---
        hybrid_pred_df = None
        if self.hybrid_features and PathGuard.get_model_path(self.strategy, "hybrid_model.txt").exists():
            hybrid_norm_df = self._build_hybrid_features(cs_df, predict_date)
            if hybrid_norm_df is not None:
                hybrid_ranker = LGBRanker()
                hybrid_ranker.load_model(self.strategy, "hybrid_model.txt")

                missing_hybrid = [f for f in self.hybrid_features if f not in hybrid_norm_df.columns]
                if missing_hybrid:
                    fill_exprs = [pl.lit(0.0).alias(c) for c in missing_hybrid]
                    hybrid_norm_df = hybrid_norm_df.with_columns(fill_exprs)

                hybrid_pred = hybrid_ranker.predict(
                    hybrid_norm_df.select(["symbol", "date"] + self.hybrid_features).fill_null(0)
                )
                hybrid_pred_df = hybrid_pred.select(["symbol", "date", "score"]).rename({"score": "hybrid_score"})
                logger.info(f"  Hybrid prediction: {len(hybrid_pred_df)} stocks")
                del hybrid_ranker, hybrid_pred, hybrid_norm_df
                gc.collect()

        return daily_pred_df, hybrid_pred_df

    def _build_hybrid_features(self, cs_df: pl.DataFrame, predict_date: date) -> Optional[pl.DataFrame]:
        """Build hybrid features (daily + m60) for prediction."""
        daily_cs = load_cs_latest("daily", n_days=WARMUP_DAYS)
        if daily_cs is None:
            return None

        hybrid_since = date(2022, 1, 1)
        daily_cs = daily_cs.filter(pl.col("date") >= hybrid_since)

        # load_cs_latest("min60") now returns daily-aggregated features directly
        min60_agg = load_cs_latest("min60", n_days=WARMUP_DAYS)

        hybrid_df = build_training_table(daily_cs, min60_agg)
        del daily_cs, min60_agg
        gc.collect()

        # Strip labels
        label_cols_present = [c for c in hybrid_df.columns if c in FORBIDDEN_LABEL_COLS]
        if label_cols_present:
            hybrid_df = hybrid_df.drop(label_cols_present)

        # Regime
        regime_feat = RegimeFeatures()
        if regime_feat.load_model():
            hybrid_df = regime_feat.predict_regime(hybrid_df)
        else:
            hybrid_df = regime_feat.build(hybrid_df)

        # Feature building - use independent store root
        hybrid_store_root = str(PathGuard.get_cache_path() / "features_predict_hybrid")
        feature_builder = FeatureBuilder(store_root=hybrid_store_root)
        feature_builder.build_streaming(hybrid_df)
        hybrid_store = feature_builder.get_store()

        # Save regime features
        regime_cols = regime_feat.get_regime_columns(hybrid_df)
        regime_feature_cols = [c for c in regime_cols
                               if c not in {"regime_trend", "regime_vol", "regime_liquidity"}]
        if regime_feature_cols:
            regime_save_cols = [c for c in regime_feature_cols if c in hybrid_df.columns]
            if regime_save_cols:
                regime_df = hybrid_df.select(["symbol", "date"] + regime_save_cols)
                hybrid_store.save_group("regime", regime_df)
                hybrid_store.update_manifest("regime", regime_df)
                del regime_df

        del hybrid_df
        gc.collect()

        # Normalize
        norm_features = self._step3_normalize_for_store(hybrid_store, self.hybrid_features)
        if norm_features is None:
            return None

        latest = norm_features.filter(pl.col("date") == predict_date)
        del norm_features
        gc.collect()
        return latest

    def _step3_normalize_for_store(self, feature_store, feature_list: List[str]) -> Optional[pl.DataFrame]:
        """Normalize features from a given store."""
        norm_features = feature_store.load_normalized_features(feature_list)
        if norm_features is not None:
            missing = [f for f in feature_list if f not in norm_features.columns]
            if missing:
                norm_features = norm_features.with_columns([pl.lit(0.0).alias(c) for c in missing])
            return norm_features

        manifest = feature_store.get_manifest()
        if manifest is None:
            return None

        normalizer = FeatureNormalization()
        group_feats = {}
        for feat in feature_list:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) > 0:
                group_name = matches["group"][0]
                group_feats.setdefault(group_name, []).append(feat)

        for group_name, feats in group_feats.items():
            group_df = feature_store.load_group(group_name, columns=feats)
            if group_df is None:
                continue
            available_feats = [f for f in feats if f in group_df.columns]
            if not available_feats:
                del group_df
                continue
            normalized = normalizer.normalize_chunked(group_df, available_feats, method="cs_winsorize_zscore")
            norm_group_name = f"norm_{group_name}"
            feature_store.save_group(norm_group_name, normalized)
            feature_store.update_manifest(norm_group_name, normalized)
            del group_df, normalized
            gc.collect()

        norm_features = feature_store.load_normalized_features(feature_list)
        if norm_features is not None:
            missing = [f for f in feature_list if f not in norm_features.columns]
            if missing:
                norm_features = norm_features.with_columns([pl.lit(0.0).alias(c) for c in missing])
        return norm_features

    # ================================================================
    # Step 6: Regime blending
    # ================================================================
    def _step6_regime_blending(self, daily_pred_df: Optional[pl.DataFrame],
                               hybrid_pred_df: Optional[pl.DataFrame],
                               latest_df: pl.DataFrame,
                               predict_date: date) -> pl.DataFrame:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 6: Regime blending")
        logger.info("=" * 60)

        # Start with daily predictions as base
        if daily_pred_df is not None:
            ensemble_df = daily_pred_df.rename({"daily_score": "score"})
        elif hybrid_pred_df is not None:
            return hybrid_pred_df.rename({"hybrid_score": "score"})
        else:
            logger.error("No predictions available")
            return pl.DataFrame()

        # Blend with hybrid if available
        if hybrid_pred_df is not None:
            ensemble_df = ensemble_df.join(
                hybrid_pred_df.select(["symbol", "hybrid_score"]),
                on="symbol", how="left"
            ).fill_null(strategy="zero")

            if self.regime_weights and "regime_trend" in latest_df.columns:
                # Use regime info from Step 2 (already computed)
                regime_map = latest_df.select(["symbol", "regime_trend"])
                ensemble_df = ensemble_df.join(regime_map, on="symbol", how="left")

                if "regime_trend" in ensemble_df.columns:
                    ensemble_df = self._apply_regime_weights(ensemble_df)
                else:
                    ensemble_df = ensemble_df.with_columns(
                        (0.55 * pl.col("score") + 0.45 * pl.col("hybrid_score")).alias("score")
                    )
            else:
                ensemble_df = ensemble_df.with_columns(
                    (0.55 * pl.col("score") + 0.45 * pl.col("hybrid_score")).alias("score")
                )

            ensemble_df = ensemble_df.drop("hybrid_score")

        # Add rank
        ensemble_df = ensemble_df.sort("score", descending=True)
        ensemble_df = ensemble_df.with_columns(
            pl.arange(1, len(ensemble_df) + 1).alias("rank")
        )

        logger.info(f"  Ensemble: {len(ensemble_df)} stocks")
        if self.regime_weights:
            for regime_name, weights in self.regime_weights.items():
                logger.info(f"    {regime_name:<16} daily={weights['daily']:.3f} hybrid={weights['hybrid']:.3f}")

        return ensemble_df

    def _apply_regime_weights(self, df: pl.DataFrame) -> pl.DataFrame:
        """Apply regime-dependent weights to daily and hybrid scores."""
        regime_ids = df["regime_trend"].to_numpy()
        daily_scores = df["score"].to_numpy()
        hybrid_scores = df["hybrid_score"].to_numpy()

        daily_w = np.full(len(regime_ids), 0.55)
        hybrid_w = np.full(len(regime_ids), 0.45)

        for regime_id, regime_name in REGIME_NAMES.items():
            if regime_name in self.regime_weights:
                mask = regime_ids == regime_id
                if mask.any():
                    daily_w[mask] = self.regime_weights[regime_name]["daily"]
                    hybrid_w[mask] = self.regime_weights[regime_name]["hybrid"]

        ensemble_score = daily_w * daily_scores + hybrid_w * hybrid_scores
        df = df.with_columns(pl.Series("score", ensemble_score))
        return df

    # ================================================================
    # Step 7: Filter via UniverseEngine (ST/suspend/new_stock/BJ/liquidity)
    # ================================================================
    def _step7_filter(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame,
                      predict_date: date) -> pl.DataFrame:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 7: Production filter (UniverseEngine)")
        logger.info("=" * 60)

        if pred_df.is_empty():
            return pred_df

        n_before = len(pred_df)

        # Use UniverseEngine for comprehensive filtering
        # UniverseEngine now uses MarketStateEngine (raw amount data)
        from engines.universe.universe_engine import UniverseEngine
        universe = UniverseEngine.build_production_universe(
            target_date=predict_date,
        )

        filtered = pred_df.filter(pl.col("symbol").is_in(universe))
        logger.info(f"  UniverseEngine filter: {n_before} → {len(filtered)}")

        # Log excluded symbols for transparency
        excluded = set(pred_df["symbol"].to_list()) - set(filtered["symbol"].to_list())
        if excluded:
            # Check which are new stocks
            new_excluded = []
            st_excluded = []
            for s in list(excluded)[:20]:
                info = UniverseEngine.get_symbol_info(s)
                if info:
                    if info.get("is_new_stock"):
                        new_excluded.append(f"{s}({info['name']},IPO:{info['list_date']})")
                    elif info.get("is_st"):
                        st_excluded.append(f"{s}({info['name']})")
            if new_excluded:
                logger.info(f"  新股排除: {', '.join(new_excluded[:10])}")
            if st_excluded:
                logger.info(f"  ST排除: {', '.join(st_excluded[:10])}")

        return filtered

    def _filter_st(self, df: pl.DataFrame) -> pl.DataFrame:
        """Filter ST stocks by name or code."""
        if "symbol" not in df.columns:
            return df

        # Try name-based filter first
        pred_with_name = SymbolNameMap.join_names(df)
        if "name" in pred_with_name.columns:
            before = len(pred_with_name)
            filtered = pred_with_name.filter(
                ~pl.col("name").str.to_uppercase().str.contains(r"^(\*?S?T|\*ST|S\*T|SST)")
            )
            # Keep only original columns
            return filtered.select(df.columns)

        # Fallback: scan tdxraw for ST codes
        st_codes = self._get_st_codes()
        if st_codes:
            return df.filter(~pl.col("symbol").is_in(st_codes))

        return df

    def _filter_suspended(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame,
                          predict_date: date) -> pl.DataFrame:
        """Filter suspended stocks (zero volume on predict date)."""
        if cs_df is None or "vol" not in cs_df.columns:
            return pred_df

        latest = cs_df.filter(pl.col("date") == predict_date)
        if latest.is_empty():
            return pred_df

        active_symbols = latest.filter(pl.col("vol") > 0)["symbol"].to_list()
        return pred_df.filter(pl.col("symbol").is_in(active_symbols))

    def _filter_low_liquidity(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame,
                              predict_date: date) -> pl.DataFrame:
        """Filter stocks with insufficient liquidity (amount < 5000 万元)."""
        if cs_df is None:
            return pred_df

        latest = cs_df.filter(pl.col("date") == predict_date)
        if latest.is_empty():
            return pred_df

        amount_col = "amount" if "amount" in latest.columns else None
        if amount_col is None:
            return pred_df

        # amount单位是万元，阈值5000万
        liquid_symbols = latest.filter(pl.col(amount_col) >= 5000)["symbol"].to_list()
        return pred_df.filter(pl.col("symbol").is_in(liquid_symbols))

    def _filter_limit(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame,
                      predict_date: date) -> pl.DataFrame:
        """Filter stocks at limit up/down."""
        if cs_df is None:
            return pred_df

        latest = cs_df.filter(pl.col("date") == predict_date)
        if latest.is_empty():
            return pred_df

        if "pct_chg" in latest.columns:
            tradable = latest.filter(
                (pl.col("pct_chg") < 9.5) & (pl.col("pct_chg") > -9.5)
            )
        elif all(c in latest.columns for c in ["open", "close", "high", "low"]):
            # Compute pct_chg from close
            prev_close = cs_df.filter(
                pl.col("date") < predict_date
            ).sort("date").group_by("symbol").agg(pl.col("close").last().alias("prev_close"))

            latest_with_prev = latest.join(prev_close, on="symbol", how="left")
            if "prev_close" in latest_with_prev.columns:
                latest_with_prev = latest_with_prev.with_columns(
                    ((pl.col("close") - pl.col("prev_close")) / (pl.col("prev_close") + 1e-10) * 100).alias("pct_chg")
                )
                tradable = latest_with_prev.filter(
                    (pl.col("pct_chg") < 9.5) & (pl.col("pct_chg") > -9.5)
                )
            else:
                return pred_df
        else:
            return pred_df

        tradable_symbols = tradable["symbol"].to_list()
        return pred_df.filter(pl.col("symbol").is_in(tradable_symbols))

    def _filter_new_stocks(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame,
                           predict_date: date) -> pl.DataFrame:
        """Filter stocks listed less than MIN_LISTING_DAYS trading days."""
        if cs_df is None:
            return pred_df

        # Count trading days per symbol
        trading_days = cs_df.group_by("symbol").agg(
            pl.col("date").count().alias("n_days")
        )
        # Only keep stocks with enough history
        mature_symbols = trading_days.filter(pl.col("n_days") >= MIN_LISTING_DAYS)["symbol"].to_list()
        return pred_df.filter(pl.col("symbol").is_in(mature_symbols))

    def _get_st_codes(self) -> set:
        """Scan tdxraw daily files for ST stock codes."""
        st_codes = set()
        raw_dir = PathGuard.get_raw_path("daily")
        if not raw_dir.exists():
            return st_codes

        for f in raw_dir.glob("*.txt"):
            try:
                first_line = f.read_text(encoding="gbk").split("\n")[0]
                # Format: "688160 步科股份 日线 前复权" or "000001 *ST平安 日线 前复权"
                parts = first_line.strip().split()
                if len(parts) >= 2:
                    name = parts[1]
                    if name.upper().startswith(("ST", "*ST", "S*ST", "SST")):
                        code = parts[0]
                        st_codes.add(code)
            except Exception:
                continue

        return st_codes

    # ================================================================
    # Step 8: Generate Top20 + save outputs
    # ================================================================
    def _step8_generate_top20(self, filtered_df: pl.DataFrame, predict_date: date):
        logger.info("\n" + "=" * 60)
        logger.info("STEP 8: Generate Top20")
        logger.info("=" * 60)

        if filtered_df.is_empty():
            logger.error("No stocks after filtering")
            return

        # Add names from UniverseEngine
        from engines.universe.universe_engine import UniverseEngine
        name_map = UniverseEngine.get_name_map()
        symbols = filtered_df["symbol"].to_list()
        names = [name_map.get(s, s) for s in symbols]
        result = filtered_df.with_columns(pl.Series("name", names))

        # Generate Top20
        signal_gen = SignalGenerator()
        top20 = signal_gen.generate_top_n(result, n=20)

        # Alpha Ecology analysis (crowding + diversification)
        top20 = self._apply_ecology_analysis(top20, predict_date)

        # Save outputs
        pred_dir = PathGuard.get_predictions_path(str(predict_date), "")
        PathGuard.ensure_dir(pred_dir)

        # predictions.parquet - all filtered predictions
        PathGuard.write_parquet(result, pred_dir / "predictions.parquet")
        logger.info(f"  Saved predictions.parquet: {len(result)} stocks (strategy={self.strategy})")

        # top20.parquet
        signal_gen.save(top20, str(predict_date))

        # meta.json
        meta = {
            "predict_date": str(predict_date),
            "strategy": self.strategy,
            "model_version": self.model_version,
            "daily_features": self.daily_features or [],
            "hybrid_features": self.hybrid_features or [],
            "regime_weights": self.regime_weights,
            "n_total_stocks": len(result),
            "n_filtered_stocks": len(filtered_df),
            "top20_symbols": top20["symbol"].to_list() if "symbol" in top20.columns else [],
        }
        meta_path = pred_dir / "meta.json"
        PathGuard.write_bytes(meta_path, json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
        logger.info(f"  Saved meta.json")

        # Print Top20
        self._print_top20(top20, predict_date)

    # ================================================================
    # Alpha Ecology Analysis (crowding + diversification)
    # ================================================================
    def _apply_ecology_analysis(self, top20: pl.DataFrame, predict_date) -> pl.DataFrame:
        """Alpha Ecology分析：拥挤检测 + 动态分散化"""
        from engines.exposure.exposure_engine import ExposureEngine
        from engines.entropy.entropy_engine import EntropyEngine
        from engines.diversification.diversification_engine import DiversificationEngine

        logger.info("\n  --- Alpha Ecology Analysis ---")

        ecology_report = {
            "predict_date": str(predict_date),
            "score_entropy": None,
            "crowding": None,
            "style_exposure": None,
            "substyle_exposure": None,
            "style_entropy": None,
            "style_collapse": None,
            "diversification_applied": False,
        }

        # 1. Score distribution entropy
        if "score" in top20.columns:
            scores = top20["score"].to_numpy()
            scores_clean = scores[~np.isnan(scores)]
            if len(scores_clean) > 1:
                n_bins = min(10, len(scores_clean))
                hist, _ = np.histogram(scores_clean, bins=n_bins, density=True)
                hist = hist[hist > 0]
                if len(hist) > 0:
                    entropy = -float(np.sum(hist * np.log(hist + 1e-10)))
                    max_entropy = np.log(n_bins)
                    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0
                    logger.info(f"  Score entropy: {norm_entropy:.3f}")
                    ecology_report["score_entropy"] = round(norm_entropy, 4)

        # 2. Factor-based analysis (requires CS data with factor columns)
        try:
            cs_df = load_cs_latest("daily", n_days=5)
            if cs_df is not None and not cs_df.is_empty():
                # Get latest day's CS data
                all_dates = sorted(cs_df["date"].unique().to_list())
                if predict_date in all_dates:
                    latest_cs = cs_df.filter(pl.col("date") == predict_date)
                else:
                    latest_cs = cs_df.filter(pl.col("date") == all_dates[-1])

                if not latest_cs.is_empty():
                    # 2a. Crowding detection
                    try:
                        from engines.crowding.crowding_engine import CrowdingEngine
                        _, crowding_report = CrowdingEngine.detect_crowding(top20, latest_cs)
                        ecology_report["crowding"] = crowding_report
                        if crowding_report.get("risk_level") in ("high", "critical"):
                            logger.warning(
                                f"  ⚠️ 拥挤风险: {crowding_report['risk_level']} "
                                f"(score={crowding_report['crowding_score']:.4f})"
                            )
                    except Exception as e:
                        logger.debug(f"  Crowding analysis skipped: {e}")

                    # 2b. Style exposure
                    style_exposure = ExposureEngine.compute_style_exposure(top20, latest_cs)
                    substyle_exposure = ExposureEngine.compute_substyle_exposure(top20, latest_cs)
                    ecology_report["style_exposure"] = {k: round(v, 4) for k, v in style_exposure.items()}
                    ecology_report["substyle_exposure"] = {k: round(v, 4) for k, v in substyle_exposure.items()}

                    if style_exposure:
                        exposure_str = ", ".join(
                            f"{ExposureEngine.STYLE_NAMES.get(k, k)}={v:.1%}"
                            for k, v in style_exposure.items()
                        )
                        logger.info(f"  Style exposure: {exposure_str}")

                    # 2c. Style entropy (use style_exposure which is properly normalized)
                    if style_exposure:
                        entropy_result = EntropyEngine.compute_style_entropy(style_exposure)
                        ecology_report["style_entropy"] = entropy_result
                        logger.info(
                            f"  Style entropy: {entropy_result['normalized_entropy']:.3f} "
                            f"({entropy_result['concentration_level']})"
                        )

                    # 2d. Style collapse detection + diversification
                    if style_exposure:
                        collapse = ExposureEngine.detect_style_collapse(style_exposure, threshold=0.50)
                        ecology_report["style_collapse"] = collapse
                        if collapse["is_collapsed"]:
                            logger.warning(
                                f"  ⚠️ 风格塌缩! {collapse['dominant_name']} "
                                f"占比 {collapse['max_pct']:.1%}"
                            )

                            # Determine regime for diversification
                            regime = "squeeze"
                            try:
                                regime_df = latest_cs.filter(
                                    pl.col("symbol").is_in(top20["symbol"].to_list())
                                )
                                if "regime_trend" in regime_df.columns:
                                    regime_id = regime_df["regime_trend"].mode()[0]
                                    from trainer.regime.regime_features import REGIME_NAMES
                                    regime = REGIME_NAMES.get(regime_id, "squeeze")
                            except Exception:
                                pass

                            diversified, div_report = DiversificationEngine.diversify_topn(
                                top20, latest_cs, regime=regime, n=20
                            )
                            if diversified.height > 0:
                                logger.info(
                                    f"  Diversification applied: regime={regime}, "
                                    f"improvement={div_report.get('improvement', 0):.3f}"
                                )
                                ecology_report["diversification_applied"] = True
                                ecology_report["diversification_report"] = {
                                    "regime": div_report.get("regime", regime),
                                    "method": div_report.get("method", "unknown"),
                                    "improvement": div_report.get("improvement", 0),
                                }
                                top20 = diversified
        except Exception as e:
            logger.debug(f"  Ecology factor analysis skipped: {e}")

        # 3. Save ecology report
        try:
            pred_dir = PathGuard.get_predictions_path(str(predict_date), "")
            PathGuard.ensure_dir(pred_dir)
            ecology_path = pred_dir / "ecology_report.json"
            PathGuard.write_bytes(
                ecology_path,
                json.dumps(ecology_report, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
            )
            logger.info(f"  Saved ecology_report.json")
        except Exception as e:
            logger.debug(f"  Failed to save ecology report: {e}")

        return top20

    # ================================================================
    # Step 9: Prediction Snapshot (for incremental retrain)
    # ================================================================
    def _step9_save_snapshot(self, ensemble_df: pl.DataFrame, predict_date: date):
        logger.info("\n" + "=" * 60)
        logger.info("STEP 9: Prediction Snapshot")
        logger.info("=" * 60)

        snapshot_dir = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
        PathGuard.ensure_dir(snapshot_dir)

        snapshot = ensemble_df.select(
            [c for c in ["symbol", "date", "score", "rank"] if c in ensemble_df.columns]
        )

        # Add regime info
        regime_cols = [c for c in ["regime_trend", "regime_vol", "regime_liquidity"]
                       if c in ensemble_df.columns]
        if regime_cols:
            for c in regime_cols:
                if c not in snapshot.columns:
                    snapshot = snapshot.with_columns(ensemble_df[c].alias(c))

        # Add model version
        snapshot = snapshot.with_columns(pl.lit(self.model_version).alias("model_version"))

        # Add selected features info
        selected_features = (self.daily_features or []) + (self.hybrid_features or [])
        snapshot = snapshot.with_columns(
            pl.lit(json.dumps(selected_features)).alias("selected_features")
        )

        snapshot_path = snapshot_dir / f"{predict_date}.parquet"
        PathGuard.write_parquet(snapshot, snapshot_path)
        logger.info(f"  Snapshot saved: {snapshot_path} ({len(snapshot)} stocks, {len(snapshot.columns)} cols)")
        logger.info(f"  Snapshot columns: {snapshot.columns}")

    # ================================================================
    # ================================================================
    # Helpers
    # ================================================================
    @staticmethod
    def _print_top20(top20, predict_date):
        logger.info(f"\n  Top 20 predictions for {predict_date}:")
        has_name = "name" in top20.columns
        for i, row in enumerate(top20.iter_rows(named=True), 1):
            score = row.get("score", 0)
            sym = row.get("symbol", "?")
            if has_name:
                name = row.get("name", "")
                logger.info(f"    {i:>2}. {sym:<10} {name:<8s}  score={score:.4f}")
            else:
                logger.info(f"    {i:>2}. {sym:<10}  score={score:.4f}")
