import gc
import json
import time
from datetime import date

import polars as pl
import numpy as np

from core.logger import Logger
from core.state_manager import StateManager
from core.execution_guard import ExecutionGuard
from core.path_guard import PathGuard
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
from trainer.regime.regime_features import RegimeFeatures, REGIME_NAMES
from trainer.audit.leakage_check import LeakageCheck
from trainer.audit.feature_survival import FeatureSurvival
from trainer.audit.event_audit import EventAudit
from trainer.model.lgb_ranker import LGBRanker
from trainer.model.rank_label import RankLabel
from trainer.model.label_engineering import LabelEngineering
from trainer.model.walkforward import WalkForward
from trainer.model.online_learning import OnlineLearning
from trainer.research.research_cache import ResearchCache
from trainer.alpha.signal_generator import SignalGenerator
from trainer.utils.memory_manager import MemoryManager
from trainer.snapshot.feature_snapshot_store import FeatureSnapshotStore
from trainer.registry.model_registry import ModelRegistry
from trainer.pipeline_checkpoint import PipelineCheckpoint
from config.feature_schema_v2 import FEATURE_VERSION, LEAKAGE_RULES

logger = Logger.get_logger("train_strict", "trainhub")

IC_RETURN_COL = "excess_return_5d"

STRICT_CONFIG = {
    "daily_start": "2014-01-01",
    "hybrid_start": "2022-01-01",
    "use_streaming": True,
    "use_time_decay": True,
    "daily_weight": 0.55,
    "hybrid_weight": 0.45,
    "time_decay_halflife": 90,
    "daily_wf_train_months": 24,
    "hybrid_wf_train_months": 12,
    "wf_test_months": 3,
    "wf_step_months": 2,
    "ic_sample_dates": 120,
    "feature_budget": 100,
    "hybrid_feature_budget": 100,
    "max_per_family": 12,
    "max_ic_correlation": 0.95,
    "max_events": 20,
    "survival_min_score": 0.15,
    "layered_selection": True,
    "skip_snapshots": True,
    "skip_walkforward": False,
    "cache_ic": True,
}

# Layered Feature Selection: each layer gets independent budget
# Prevents cross-layer competition where CS features dominate events
LAYERED_BUDGET = {
    "raw_factors":       {"budget": 25, "min_budget": 15, "max_per_family": 15},
    "events":            {"budget": 20, "min_budget": 10, "max_per_family": 20},
    "cross_sectional":   {"budget": 20, "min_budget": 10, "max_per_family": 15},
    "decay":             {"budget": 12, "min_budget": 5,  "max_per_family": 10},
    "interactions":      {"budget": 8,  "min_budget": 3,  "max_per_family": 8},
    "regime":            {"budget": 8,  "min_budget": 3,  "max_per_family": 8},
    "m60_stats":         {"budget": 12, "min_budget": 5,  "max_per_family": 12},
    "intraday_context":  {"budget": 10, "min_budget": 5,  "max_per_family": 10},
    "signals":           {"budget": 5,  "min_budget": 2,  "max_per_family": 5},
    "alpha_ecology":     {"budget": 8,  "min_budget": 3,  "max_per_family": 8},
}

REGIME_WEIGHTS_DEFAULT = {
    "squeeze": {"daily": 0.60, "hybrid": 0.40},
    "strong_trend": {"daily": 0.50, "hybrid": 0.50},
    "weak_trend": {"daily": 0.55, "hybrid": 0.45},
    "panic": {"daily": 0.70, "hybrid": 0.30},
    "momentum": {"daily": 0.50, "hybrid": 0.50},
    "reversal": {"daily": 0.55, "hybrid": 0.45},
}


@PipelineRegistry.register("train_strict", layer="validation", description="Dual-model: Daily(2014~) + Hybrid(2022~) + Regime Router + Ensemble")
class TrainStrictPipeline(BasePipeline):
    name = "train_strict"
    layer = "validation"
    description = "Dual-model: Daily(2014~) + Hybrid(2022~) + Regime Router + Ensemble"

    PHASE_ORDER = [
        "build_features", "feature_selection", "normalize_features",
        "alpha_ecology", "train_daily", "train_hybrid",
        "regime_router", "walkforward", "ensemble", "ecology_research",
    ]

    def __init__(self):
        self.cfg = STRICT_CONFIG.copy()
        self.regime_weights = REGIME_WEIGHTS_DEFAULT.copy()
        self.daily_ranker = None
        self.hybrid_ranker = None
        self._hybrid_feature_store = None
        self._redundancy_weights = {}  # Alpha Ecology: per-feature redundancy penalty

    def validate_prerequisites(self) -> bool:
        if not MemoryManager.check_available("train_strict", required_gb=3.0):
            return False
        return True

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("trainhub"):
            t0 = time.time()
            if kwargs.get("config"):
                self.cfg.update(kwargs["config"])

            logger.info("=" * 80)
            logger.info("Pipeline: train_strict (Dual-Model Production Training)")
            logger.info("  Daily Long-term:  2014-2026 (daily features only)")
            logger.info("  Hybrid Short-term: 2022-2026 (daily + m60 features)")
            logger.info("  Regime Router:     regime-dependent weight blending")
            logger.info("  Ensemble:          regime-weighted alpha fusion")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            label_df, feature_store, all_daily_features, latest_cs_date, latest_df = self._phase_build_daily_features()
            if label_df is None:
                return False

            selected_daily = self._phase_feature_selection(label_df, feature_store, all_daily_features)

            self._phase_normalize_features(feature_store, selected_daily)

            # Alpha Ecology: Decay + Cluster analysis
            selected_daily = self._phase_alpha_ecology(feature_store, selected_daily)

            daily_pred, selected_daily = self._phase_train_daily(
                label_df, feature_store, selected_daily, latest_cs_date, latest_df
            )
            if daily_pred is None:
                logger.error("Daily model training failed")
                return False

            hybrid_pred_df, selected_hybrid = self._phase_train_hybrid(
                latest_df, selected_daily, latest_cs_date
            )

            self._phase_regime_router(label_df, feature_store, selected_daily, selected_hybrid)

            self._phase_walkforward(label_df, feature_store, selected_daily, selected_hybrid)

            self._phase_ensemble(latest_df, latest_cs_date, daily_pred, hybrid_pred_df)

            self._phase_ecology_research()

            elapsed = time.time() - t0
            StateManager.set_last_update("trainhub", date.today().isoformat())
            StateManager.save()
            logger.info(f"\nPipeline train_strict completed in {elapsed:.1f}s")
            return True

    # ================================================================
    # Phase 1: Build daily features (streaming to disk)
    # ================================================================

    def _phase_build_daily_features(self):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 1: Build Daily Features (streaming to disk)")
        logger.info("=" * 80)

        logger.info("\n[1/6] Loading daily CS (2014~, no min60)...")
        daily_cs = load_cs("daily", start_date=self.cfg["daily_start"])
        if daily_cs is None:
            logger.error("Failed to load daily CS")
            return None, None, None, None, None
        logger.info(f"  Daily CS: {len(daily_cs):,} records, {len(daily_cs.columns)} columns")
        MemoryManager.log_status("after_daily_load")

        if "close" not in daily_cs.columns:
            daily_cs = build_training_table(daily_cs, min60_agg=None)
        else:
            daily_cs = daily_cs.sort(["symbol", "date"])

        logger.info("\n[2/6] Label engineering...")
        label_eng = LabelEngineering(close_col="close")
        daily_cs = label_eng.build_all_labels(daily_cs)

        # Get latest CS date BEFORE filtering (for prediction)
        all_cs_dates = sorted(daily_cs["date"].unique().to_list())
        latest_cs_date = all_cs_dates[-1]
        logger.info(f"  Latest CS date: {latest_cs_date}")

        # Now filter for training (need labels)
        daily_cs_labeled = daily_cs.filter(pl.col("future_return_5d").is_not_null())
        logger.info(f"  After label filter: {len(daily_cs_labeled):,} rows (training), latest labeled: {daily_cs_labeled['date'].max()}")

        # Apply Train Universe Filter (ST/new_stock/BJ/delisting removal)
        logger.info("\n[2.5/6] Train Universe Filter (UniverseEngine)...")
        from engines.universe.universe_engine import UniverseEngine
        daily_cs_labeled = UniverseEngine.build_train_universe(daily_cs_labeled)
        MemoryManager.log_status("after_universe_filter")
        MemoryManager.log_status("after_labels")

        logger.info("\n[3/6] Regime features (before feature builder)...")
        regime_feat = RegimeFeatures()
        daily_cs = regime_feat.build(daily_cs)
        regime_feat.save_model()
        regime_cols = regime_feat.get_regime_columns(daily_cs)
        regime_feature_cols = [c for c in regime_cols
                               if c not in {"regime_trend", "regime_vol", "regime_liquidity"}]
        logger.info(f"  Regime features: {len(regime_feature_cols)}")

        # Create latest_df for prediction AFTER regime build (need regime_trend column)
        predict_cols = [c for c in ["symbol", "date", "close", "vol", "regime_trend", "regime_vol", "regime_liquidity"]
                        if c in daily_cs.columns]
        latest_df = daily_cs.filter(pl.col("date") == latest_cs_date).select(predict_cols)
        logger.info(f"  Latest day stocks for prediction: {len(latest_df)}")

        # Build features from ALL dates (including latest without labels)
        logger.info("\n[4/6] Feature building (streaming, ALL dates including latest)...")
        feature_builder = FeatureBuilder()
        feature_builder.build_streaming(daily_cs)
        all_features = feature_builder.get_all_feature_cols()
        feature_classes = classify_features_by_availability(all_features)
        all_daily_features = feature_classes["daily"]
        logger.info(f"  Daily features from builder: {len(all_daily_features)}")

        logger.info("\n[5/6] Saving regime features to store...")
        feature_store = feature_builder.get_store()
        regime_save_cols = [c for c in regime_feature_cols if c in daily_cs.columns]
        if regime_save_cols:
            regime_df = daily_cs.select(["symbol", "date"] + regime_save_cols)
            feature_store.save_group("regime", regime_df)
            feature_store.update_manifest("regime", regime_df)
            all_daily_features.extend(regime_save_cols)
            del regime_df
        logger.info(f"  Total daily features (with regime): {len(all_daily_features)}")
        gc.collect()

        # Create label_df from labeled data only (for training)
        # Use daily_cs (has regime columns) filtered by labeled dates
        labeled_dates = set(daily_cs_labeled["date"].unique().to_list())
        label_cols = ["symbol", "date", "close", "regime_trend", "regime_vol", "regime_liquidity",
                      "label_rank_bin", IC_RETURN_COL]
        label_cols = [c for c in label_cols if c in daily_cs.columns]
        label_df = daily_cs.filter(pl.col("date").is_in(labeled_dates)).select(label_cols)
        del daily_cs, daily_cs_labeled
        gc.collect()

        # V2: Generate immutable feature snapshots for each date (optional, skip for speed)
        if not self.cfg.get("skip_snapshots", True):
            logger.info("\n[6/6] Generating immutable feature snapshots...")
            snapshot_store = FeatureSnapshotStore()
            all_dates = sorted(label_df["date"].unique().to_list())
            # Snapshot only for 2022+ (hybrid range) to save time/space
            snapshot_start = date(2022, 1, 1)
            snapshot_dates = [d for d in all_dates if d >= snapshot_start]
            logger.info(f"  Snapshot range: {snapshot_dates[0]} ~ {snapshot_dates[-1]} ({len(snapshot_dates)} dates)")

            # Load all feature groups and save as daily snapshots
            all_feature_df = feature_store.load_normalized_features(all_daily_features)
            if all_feature_df is not None:
                for snap_date in snapshot_dates:
                    day_df = all_feature_df.filter(pl.col("date") == snap_date)
                    if not day_df.is_empty():
                        snapshot_store.save_snapshot(
                            str(snap_date), day_df,
                            metadata={"feature_version": FEATURE_VERSION, "source": "train_strict_phase1"}
                        )
                del all_feature_df
                gc.collect()
            logger.info(f"  Snapshots generated: {len(snapshot_store.list_snapshot_dates())} dates")
        else:
            logger.info("\n[6/6] Skipping snapshot generation (skip_snapshots=True)")

        logger.info(f"  PHASE 1 complete: label_df={len(label_df):,} rows, {len(all_daily_features)} daily features on disk, predict_date={latest_cs_date}, feature_version={FEATURE_VERSION}")
        MemoryManager.log_status("phase1_complete")
        return label_df, feature_store, all_daily_features, latest_cs_date, latest_df

    # ================================================================
    # Phase 2: Feature Selection (Layered: per-layer budget + IC + Leakage)
    # ================================================================

    @staticmethod
    def _classify_feature_layer(feat: str) -> str:
        """Classify a feature into its selection layer for hierarchical selection."""
        if feat.startswith("eco_"):
            return "alpha_ecology"
        if feat.startswith("ictx_") or feat.startswith("st60_"):
            return "intraday_context"
        if feat.startswith("ev60_"):
            return "events"
        if feat.startswith("m60_"):
            return "m60_stats"
        if feat.startswith("cs_"):
            return "cross_sectional"
        if feat.startswith("decay_"):
            return "decay"
        if feat.startswith("inter_"):
            return "interactions"
        if feat.startswith("ev_"):
            return "events"
        if feat.startswith("sig_") or feat.startswith("fresh_") or feat.startswith("combo_"):
            return "signals"
        if feat.startswith("regime_") or feat.startswith("mkt_"):
            return "regime"
        return "raw_factors"

    def _phase_feature_selection(self, label_df, feature_store, all_daily_features):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 2: Feature Selection (Layered Selection)")
        logger.info("=" * 80)

        research = ResearchCache()
        regime_map_cols = [c for c in ["date", "regime_trend", "regime_vol", "regime_liquidity"] if c in label_df.columns]
        research.set_regime_map(label_df.group_by("date").agg([pl.col(c).first().alias(c) for c in regime_map_cols if c != "date"]))

        # Try loading cached IC results first
        ic_return_col = IC_RETURN_COL if IC_RETURN_COL in label_df.columns else "future_return"
        ic_loaded = False
        if self.cfg.get("cache_ic", True):
            ic_loaded = research.load()
            if ic_loaded and research.get_daily_ic() is not None:
                n_cached = len(research.get_daily_ic()["feature"].unique())
                logger.info(f"  Loaded cached IC matrix: {n_cached} features")
                # Verify cache covers all needed features
                cached_features = set(research.get_daily_ic()["feature"].unique().to_list())
                missing = [f for f in all_daily_features if f not in cached_features]
                if len(missing) > len(all_daily_features) * 0.3:
                    logger.info(f"  Cache missing {len(missing)}/{len(all_daily_features)} features, recomputing")
                    ic_loaded = False
                else:
                    # Compute stats from cached IC
                    research.compute_feature_stats()

        if not ic_loaded:
            logger.info("\n[1/5] IC Matrix (streaming, %d sample dates)..." % self.cfg["ic_sample_dates"])
            research.compute_daily_ic_matrix_streaming(
                label_df.select(["symbol", "date", ic_return_col]),
                feature_store,
                all_daily_features,
                return_col=ic_return_col,
                n_sample_dates=self.cfg["ic_sample_dates"],
            )
            # Save IC cache for future runs
            if self.cfg.get("cache_ic", True):
                research.save()

        ic_results = research.get_ic_results_dict()
        daily_ic_df = research.get_daily_ic()
        n_sig = sum(1 for v in ic_results.values() if v.get("is_significant", False))
        logger.info(f"  IC computed: {len(ic_results)} features, {n_sig} significant")

        logger.info("\n[2/5] Feature Survival Analysis...")
        regime_map = research._regime_map
        survival = FeatureSurvival(max_ic_correlation=self.cfg["max_ic_correlation"])
        survival_df = survival.analyze(daily_ic_df, regime_map=regime_map, feature_cols=list(ic_results.keys()))
        if not survival_df.is_empty():
            research._survival_df = survival_df
            prod_features = survival.filter_production_ready(survival_df, min_score=self.cfg.get("survival_min_score", 0.15))
            logger.info(f"  Production-ready by survival: {len(prod_features)}")
        else:
            prod_features = list(ic_results.keys())

        # Use layered selection or fallback to flat selection
        use_layered = self.cfg.get("layered_selection", True)
        if use_layered:
            selected_features = self._layered_feature_selection(
                survival_df, daily_ic_df, ic_results, all_daily_features, prod_features
            )
        else:
            selected_features = self._flat_feature_selection(
                survival_df, daily_ic_df, ic_results, all_daily_features
            )

        logger.info("\n[5/5] Leakage check...")
        leakage_check = LeakageCheck()
        leakage_issues = leakage_check.check_dataframe(label_df, selected_features)
        n_leaked = 0
        for category, cols in leakage_issues.items():
            if cols:
                n_leaked += len(cols)
                selected_features = [f for f in selected_features if f not in cols]
        logger.info(f"  After leakage removal: {len(selected_features)} (removed {n_leaked})")

        research.save()
        return selected_features

    def _layered_feature_selection(self, survival_df, daily_ic_df, ic_results, all_daily_features, prod_features):
        """Layered Feature Selection: each layer gets independent budget.
        Prevents cross-layer competition where CS features dominate events.
        """
        logger.info("\n[3/5] Layered Feature Selection...")

        # Step 1: Classify all production-ready features into layers
        layer_features = {}
        for feat in prod_features:
            layer = self._classify_feature_layer(feat)
            layer_features.setdefault(layer, []).append(feat)

        logger.info(f"  Production-ready features by layer:")
        for layer, feats in sorted(layer_features.items()):
            logger.info(f"    {layer:<20} {len(feats):>4} features")

        # Step 2: Within each layer, select by IC ranking + survival score
        selected_features = []
        layer_report = {}
        max_corr = self.cfg["max_ic_correlation"]

        for layer_name, layer_cfg in LAYERED_BUDGET.items():
            candidates = layer_features.get(layer_name, [])
            if not candidates:
                logger.info(f"  Layer '{layer_name}': 0 candidates, skipped")
                continue

            budget = layer_cfg["budget"]
            min_budget = layer_cfg["min_budget"]
            max_per_fam = layer_cfg["max_per_family"]

            # Rank candidates by survival score (if available) or IC
            if not survival_df.is_empty():
                layer_survival = survival_df.filter(pl.col("feature").is_in(candidates))
                if not layer_survival.is_empty():
                    ranked = layer_survival.sort("survival_score", descending=True)
                    # Apply max_per_family within layer
                    family_count = {}
                    layer_selected = []
                    for row in ranked.iter_rows(named=True):
                        family = row.get("family", "other")
                        if family_count.get(family, 0) >= max_per_fam:
                            continue
                        score = row.get("survival_score", 0)
                        if score < 0.10:
                            continue
                        layer_selected.append(row["feature"])
                        family_count[family] = family_count.get(family, 0) + 1
                        if len(layer_selected) >= budget:
                            break
                    # Ensure minimum budget
                    if len(layer_selected) < min_budget:
                        remaining = [f for f in candidates if f not in layer_selected]
                        # Fill by IC mean
                        remaining.sort(key=lambda f: abs(ic_results.get(f, {}).get("ic_mean", 0)), reverse=True)
                        layer_selected.extend(remaining[:min_budget - len(layer_selected)])
                else:
                    # No survival data, select by IC
                    candidates.sort(key=lambda f: abs(ic_results.get(f, {}).get("ic_mean", 0)), reverse=True)
                    layer_selected = candidates[:budget]
            else:
                # No survival data, select by IC
                candidates.sort(key=lambda f: abs(ic_results.get(f, {}).get("ic_mean", 0)), reverse=True)
                layer_selected = candidates[:budget]

            # IC correlation dedup within layer (with high threshold)
            if len(layer_selected) > 3 and not survival_df.is_empty():
                layer_survival_for_dedup = survival_df.filter(pl.col("feature").is_in(layer_selected))
                if not layer_survival_for_dedup.is_empty():
                    layer_selected = FeatureSurvival.deduplicate_by_ic_correlation(
                        layer_survival_for_dedup, daily_ic_df, max_corr=max_corr
                    )

            selected_features.extend(layer_selected)
            layer_report[layer_name] = {
                "candidates": len(candidates),
                "selected": len(layer_selected),
                "budget": budget,
            }
            logger.info(f"  Layer '{layer_name}': {len(candidates)} → {len(layer_selected)} (budget={budget})")

        total = len(selected_features)
        logger.info(f"\n  Layered selection total: {total} features")
        logger.info(f"  {'Layer':<20} {'Cand':>5} {'Sel':>5} {'Budget':>6} {'Fill':>6}")
        logger.info(f"  {'-'*50}")
        for layer_name, report in layer_report.items():
            fill = f"{report['selected']/report['budget']*100:.0f}%"
            logger.info(f"  {layer_name:<20} {report['candidates']:>5} {report['selected']:>5} {report['budget']:>6} {fill:>6}")

        return selected_features

    def _flat_feature_selection(self, survival_df, daily_ic_df, ic_results, all_daily_features):
        """Fallback: flat feature selection (original approach with relaxed params)."""
        logger.info("\n[3/5] Information Increment Selection (budget=%d, max_per_family=%d)..." % (
            self.cfg["feature_budget"], self.cfg["max_per_family"]))
        if not survival_df.is_empty():
            selected_features = FeatureSurvival.select_by_information_increment(
                survival_df,
                budget=self.cfg["feature_budget"],
                max_per_family=self.cfg["max_per_family"],
            )
        else:
            feature_grouper = FeatureGroups()
            family_features = feature_grouper.build_groups_from_manifest(all_daily_features)
            family_allocator = FamilyAllocator(total_budget=self.cfg["feature_budget"])
            selected_features, _ = family_allocator.allocate(family_features, ic_results)
        logger.info(f"  After information increment: {len(selected_features)}")

        logger.info("\n[4/5] IC Correlation Deduplication (max_corr=%.2f)..." % self.cfg["max_ic_correlation"])
        if not survival_df.is_empty() and len(selected_features) > 5:
            selected_features = FeatureSurvival.deduplicate_by_ic_correlation(
                survival_df.filter(pl.col("feature").is_in(selected_features)),
                daily_ic_df, max_corr=self.cfg["max_ic_correlation"],
            )
            logger.info(f"  After IC dedup: {len(selected_features)}")

        return selected_features

    # ================================================================
    # Phase 3: Normalize features by group (streaming, each group saved separately)
    # ================================================================

    def _phase_normalize_features(self, feature_store, selected_features):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 3: Normalize Features by Group (streaming, per-group save)")
        logger.info("=" * 80)

        manifest = feature_store.get_manifest()
        if manifest is None:
            logger.error("Feature store manifest not found")
            return

        group_feats = {}
        for feat in selected_features:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) > 0:
                group_name = matches["group"][0]
                group_feats.setdefault(group_name, []).append(feat)

        logger.info(f"  Features to normalize: {len(selected_features)} across {len(group_feats)} groups")

        normalizer = FeatureNormalization()
        total_normalized = 0

        for gi, (group_name, feats) in enumerate(group_feats.items()):
            norm_group_name = f"norm_{group_name}"
            logger.info(f"  [{gi + 1}/{len(group_feats)}] Group '{group_name}' → '{norm_group_name}': {len(feats)} features")
            group_df = feature_store.load_group(group_name, columns=feats)
            if group_df is None:
                logger.warning(f"    Failed to load group '{group_name}', skipping")
                continue

            available_feats = [f for f in feats if f in group_df.columns]
            if not available_feats:
                del group_df
                continue

            logger.info(f"    Loaded {len(group_df):,} rows, normalizing chunked by month...")
            normalized = normalizer.normalize_chunked(group_df, available_feats, method="cs_winsorize_zscore")
            del group_df
            gc.collect()

            feature_store.save_group(norm_group_name, normalized)
            feature_store.update_manifest(norm_group_name, normalized)
            total_normalized += len(available_feats)
            del normalized
            gc.collect()
            MemoryManager.log_status(f"norm_{group_name}")

        logger.info(f"  PHASE 3 complete: {total_normalized} features normalized across {len(group_feats)} groups")

    # ================================================================
    # Phase 3.5: Alpha Ecology - Decay + Cluster Analysis
    # ================================================================

    def _phase_alpha_ecology(self, feature_store, selected_daily):
        """Analyze alpha ecology using full EcologyResearch system (8-step analysis)."""
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 3.5: Alpha Ecology (Full Ecology Research)")
        logger.info("=" * 80)

        ic_path = PathGuard.get_project_root() / "storage" / "research" / "daily_ic.parquet"
        if not ic_path.exists():
            logger.info("  No IC data available, skipping alpha ecology")
            return selected_daily

        try:
            from trainer.research.ecology_research import EcologyResearch
            from core.registry.alpha_registry import AlphaRegistry
            from engines.alpha.alpha_cluster import AlphaClusterEngine

            ic_df = PathGuard.read_parquet(ic_path)

            # --- Run Full Ecology Research (8 steps) ---
            # cs_df not available in this context, pass empty DataFrame
            cs_df = pl.DataFrame()
            results = EcologyResearch.run_full_analysis(ic_df, cs_df, regime_df=None)

            # --- Save all research outputs ---
            EcologyResearch.save_research_outputs(results)

            # --- Query AlphaRegistry for healthy + diverse features ---
            registry = AlphaRegistry.get_instance()
            healthy_features = registry.get_healthy_features(min_health=0.2)
            diverse_features = registry.get_diverse_features(max_per_cluster=2)

            # Intersect healthy + diverse with selected_daily
            ecology_pass = set(healthy_features) & set(diverse_features)
            filtered_daily = [f for f in selected_daily if f in ecology_pass]

            n_dead = len(selected_daily) - len(filtered_daily)
            if n_dead > 0:
                removed = [f for f in selected_daily if f not in ecology_pass]
                logger.info(f"  Removing {n_dead} features (unhealthy or redundant): {removed[:5]}...")
                selected_daily = filtered_daily

            # --- Compute redundancy weights from cluster_reports ---
            cluster_reports = results.get("cluster_reports", {})
            feat_to_cluster = results.get("feat_to_cluster", {})
            if cluster_reports and feat_to_cluster:
                self._redundancy_weights = AlphaClusterEngine.compute_redundancy_penalty(
                    cluster_reports, feat_to_cluster
                )
            else:
                self._redundancy_weights = {}

            # --- Comprehensive ecology summary ---
            decay_reports = results.get("decay_reports", {})
            health_profiles = results.get("health_profiles", {})
            n_healthy = sum(1 for p in health_profiles.values() if p.get("health_level") == "healthy")
            n_warning = sum(1 for p in health_profiles.values() if p.get("health_level") == "warning")
            n_decaying = sum(1 for p in health_profiles.values() if p.get("health_level") == "decaying")
            n_dead_health = sum(1 for p in health_profiles.values() if p.get("health_level") == "dead")
            n_clusters = len(cluster_reports)

            logger.info(f"\n  === Alpha Ecology Summary ===")
            logger.info(f"  Features analyzed: {len(decay_reports)}")
            logger.info(f"  Health: {n_healthy} healthy, {n_warning} warning, {n_decaying} decaying, {n_dead_health} dead")
            logger.info(f"  Clusters: {n_clusters}")
            logger.info(f"  Healthy features (min_health=0.2): {len(healthy_features)}")
            logger.info(f"  Diverse features (max_per_cluster=2): {len(diverse_features)}")
            logger.info(f"  Ecology pass (healthy & diverse): {len(ecology_pass)}")
            logger.info(f"  Selected daily after ecology filter: {len(selected_daily)}")
            logger.info(f"  Redundancy weights computed: {len(self._redundancy_weights)}")
            logger.info(f"  Alpha Ecology complete: {len(selected_daily)} features remaining")

        except Exception as e:
            logger.warning(f"  Alpha Ecology failed (non-fatal): {e}")
            import traceback
            traceback.print_exc()

        return selected_daily

    # ================================================================
    # Phase 4: Train Daily Long-term Model (2014-2026)
    # ================================================================

    def _phase_train_daily(self, label_df, feature_store, selected_daily, latest_cs_date, latest_df):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 4: Train Daily Long-term Model (2014-2026)")
        logger.info("=" * 80)

        all_dates = sorted(label_df["date"].unique().to_list())
        split_idx = int(len(all_dates) * 0.8)
        split_date = all_dates[split_idx]
        logger.info(f"  Split date: {split_date} (80% train)")
        logger.info(f"  Latest CS date (for prediction): {latest_cs_date}")
        logger.info(f"  Features: {len(selected_daily)}")

        logger.info("  Loading normalized features for training...")
        norm_features = feature_store.load_normalized_features(selected_daily)
        if norm_features is None:
            logger.error("Failed to load normalized features")
            return None, selected_daily

        train_label = label_df.filter(pl.col("date") < split_date)
        valid_label = label_df.filter(pl.col("date") >= split_date)

        train_feature = norm_features.join(train_label.select(["symbol", "date"]), on=["symbol", "date"], how="inner")
        valid_feature = norm_features.join(valid_label.select(["symbol", "date"]), on=["symbol", "date"], how="inner")
        # Use latest CS date for prediction (not latest label date)
        latest_feature = norm_features.join(latest_df.select(["symbol", "date"]), on=["symbol", "date"], how="inner")
        del norm_features
        gc.collect()

        missing_daily = [f for f in selected_daily if f not in train_feature.columns]
        if missing_daily:
            logger.info(f"  Filling {len(missing_daily)} missing features with 0")
            fill_exprs = [pl.lit(0.0).alias(c) for c in missing_daily]
            train_feature = train_feature.with_columns(fill_exprs)
            valid_feature = valid_feature.with_columns(fill_exprs)
            latest_feature = latest_feature.with_columns(fill_exprs)

        logger.info(f"  Train: {len(train_label):,} rows, Valid: {len(valid_label):,} rows, Features: {len(selected_daily)}")

        daily_ranker = LGBRanker(label_col="label_rank_bin")
        X_train = train_feature.select(selected_daily).fill_null(0).to_numpy()
        y_train = train_label.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
        train_groups = train_label.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()
        X_valid = valid_feature.select(selected_daily).fill_null(0).to_numpy()
        y_valid = valid_label.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
        valid_groups = valid_label.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()
        del train_label, valid_label, train_feature, valid_feature
        gc.collect()

        daily_ranker.fit_from_arrays(X_train, y_train, train_groups, selected_daily,
                                     X_valid=X_valid, y_valid=y_valid, valid_groups=valid_groups)
        del X_train, y_train, X_valid, y_valid
        gc.collect()

        daily_ranker.save_model("production", "daily_model.txt")
        daily_pred = daily_ranker.predict(latest_feature.select(["symbol", "date"] + selected_daily).fill_null(0))
        self.daily_ranker = daily_ranker

        # V2: Record model version to registry
        ModelRegistry.record_model_version(
            model_name="daily_model",
            metrics={
                "n_features": len(selected_daily),
                "feature_budget": self.cfg["feature_budget"],
            },
            feature_version=FEATURE_VERSION,
            train_window={"start": self.cfg["daily_start"], "end": str(latest_cs_date)},
        )
        ModelRegistry.promote_to_production("daily_model")

        logger.info("  Daily model saved. Top features:")
        for feat, imp in sorted(daily_ranker.feature_importance.items(), key=lambda x: -x[1])[:10]:
            logger.info(f"    {feat:<30} gain={imp:.1f}")
        del latest_feature
        gc.collect()
        MemoryManager.log_status("after_daily_train")

        return daily_pred, selected_daily

    # ================================================================
    # Phase 5: Train Hybrid Short-term Model (2022-2026)
    # ================================================================

    def _phase_train_hybrid(self, latest_df, selected_daily, latest_cs_date):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 5: Train Hybrid Short-term Model (2022-2026)")
        logger.info("=" * 80)

        logger.info("\n[1/5] Loading daily CS (2022~)...")
        hybrid_daily = load_cs("daily", start_date=self.cfg["hybrid_start"])
        if hybrid_daily is None:
            logger.error("Failed to load hybrid daily CS")
            return None, []
        logger.info(f"  Hybrid daily: {len(hybrid_daily):,} records")
        MemoryManager.log_status("after_hybrid_daily_load")

        logger.info("\n[2/5] Loading min60 aggregation...")
        min60_agg = aggregate_min60_yearly()
        hybrid_df = build_training_table(hybrid_daily, min60_agg)
        del hybrid_daily, min60_agg
        gc.collect()
        logger.info(f"  Hybrid table: {len(hybrid_df):,} rows, {len(hybrid_df.columns)} columns")
        MemoryManager.log_status("after_hybrid_table")

        logger.info("\n[3/5] Label engineering + Feature building...")
        label_eng = LabelEngineering(close_col="close")
        hybrid_df = label_eng.build_all_labels(hybrid_df)

        # Build features from ALL dates (including latest without labels)
        regime_feat = RegimeFeatures()
        hybrid_df = regime_feat.build(hybrid_df)
        regime_cols = regime_feat.get_regime_columns(hybrid_df)
        regime_feature_cols = [c for c in regime_cols
                               if c not in {"regime_trend", "regime_vol", "regime_liquidity"}]

        # Use SEPARATE feature store root for hybrid to avoid destroying daily store
        hybrid_store_root = str(PathGuard.get_cache_path() / "features_hybrid")
        feature_builder = FeatureBuilder(store_root=hybrid_store_root)
        feature_builder.build_streaming(hybrid_df)
        all_features = feature_builder.get_all_feature_cols()
        feature_classes = classify_features_by_availability(all_features)
        hybrid_feature_store = feature_builder.get_store()

        if regime_feature_cols:
            regime_save_cols = [c for c in regime_feature_cols if c in hybrid_df.columns]
            if regime_save_cols:
                regime_df = hybrid_df.select(["symbol", "date"] + regime_save_cols)
                hybrid_feature_store.save_group("regime", regime_df)
                hybrid_feature_store.update_manifest("regime", regime_df)
                del regime_df

        logger.info(f"  Hybrid features: {len(feature_classes['daily'])} daily + {len(feature_classes['m60'])} m60")

        # Now filter for training (need labels)
        hybrid_df_labeled = hybrid_df.filter(pl.col("future_return_5d").is_not_null())
        logger.info(f"  Hybrid labeled rows for training: {len(hybrid_df_labeled):,}")

        hybrid_budget = self.cfg.get("hybrid_feature_budget", 60)
        selected_hybrid_daily = [f for f in selected_daily if f in all_features]
        m60_all = [f for f in feature_classes["m60"] if f in all_features]

        if len(selected_hybrid_daily) + len(m60_all) > hybrid_budget:
            from trainer.research.research_cache import ResearchCache as RC
            hybrid_research = ResearchCache()
            hybrid_label_cols = [c for c in ["symbol", "date", "excess_return_5d"] if c in hybrid_df_labeled.columns]
            if "excess_return_5d" in hybrid_df_labeled.columns:
                hybrid_research.compute_daily_ic_matrix_streaming(
                    hybrid_df_labeled.select(hybrid_label_cols),
                    hybrid_feature_store,
                    selected_hybrid_daily + m60_all,
                    return_col="excess_return_5d",
                    n_sample_dates=60,
                )
                hybrid_ic = hybrid_research.get_ic_results_dict()
                hybrid_grouper = FeatureGroups()
                hybrid_family = hybrid_grouper.build_groups_from_manifest(selected_hybrid_daily + m60_all)
                hybrid_allocator = FamilyAllocator(total_budget=hybrid_budget)
                selected_hybrid, _ = hybrid_allocator.allocate(hybrid_family, hybrid_ic)
                logger.info(f"  Hybrid IC-selected: {len(selected_hybrid)} features (budget={hybrid_budget})")
            else:
                m60_budget = hybrid_budget - len(selected_hybrid_daily)
                if m60_budget > 0 and len(m60_all) > m60_budget:
                    m60_selected = m60_all[:m60_budget]
                else:
                    m60_selected = m60_all
                selected_hybrid = selected_hybrid_daily + m60_selected
                logger.info(f"  Hybrid features (no IC): {len(selected_hybrid)}")
        else:
            selected_hybrid = selected_hybrid_daily + m60_all
            logger.info(f"  Selected hybrid features: {len(selected_hybrid)} ({len(selected_hybrid_daily)} daily + {len(m60_all)} m60)")

        logger.info("\n[4/5] Normalize features by group...")
        self._normalize_hybrid_features(hybrid_feature_store, selected_hybrid)

        if "label_rank_bin" not in hybrid_df_labeled.columns:
            rank_label = RankLabel()
            hybrid_df_labeled = rank_label.build(hybrid_df_labeled)

        online_learn = OnlineLearning(recent_weight=1.0, decay_halflife_days=self.cfg["time_decay_halflife"])
        hybrid_df_labeled = online_learn.compute_sample_weights(hybrid_df_labeled)
        MemoryManager.log_status("after_hybrid_normalize")

        logger.info("\n[5/5] Training Hybrid Model...")
        all_dates = sorted(hybrid_df_labeled["date"].unique().to_list())
        h_split_idx = int(len(all_dates) * 0.8)
        h_split_date = all_dates[h_split_idx]

        label_cols = ["symbol", "date", "regime_trend", "regime_vol", "regime_liquidity",
                      "label_rank_bin", IC_RETURN_COL, "sample_weight"]
        label_cols = [c for c in label_cols if c in hybrid_df_labeled.columns]
        hybrid_label = hybrid_df_labeled.select(label_cols)
        del hybrid_df, hybrid_df_labeled
        gc.collect()

        norm_features = hybrid_feature_store.load_normalized_features(selected_hybrid)
        if norm_features is None:
            logger.error("Failed to load normalized hybrid features")
            return None, selected_hybrid

        train_label = hybrid_label.filter(pl.col("date") < h_split_date)
        valid_label = hybrid_label.filter(pl.col("date") >= h_split_date)
        train_feature = norm_features.join(train_label.select(["symbol", "date"]), on=["symbol", "date"], how="inner")
        valid_feature = norm_features.join(valid_label.select(["symbol", "date"]), on=["symbol", "date"], how="inner")
        latest_feature = norm_features.join(latest_df.select(["symbol", "date"]), on=["symbol", "date"], how="inner")
        del norm_features
        gc.collect()

        missing_hybrid = [f for f in selected_hybrid if f not in train_feature.columns]
        if missing_hybrid:
            logger.info(f"  Filling {len(missing_hybrid)} missing features with 0")
            fill_exprs = [pl.lit(0.0).alias(c) for c in missing_hybrid]
            train_feature = train_feature.with_columns(fill_exprs)
            valid_feature = valid_feature.with_columns(fill_exprs)
            latest_feature = latest_feature.with_columns(fill_exprs)

        logger.info(f"  Train: {len(train_label):,} rows, Valid: {len(valid_label):,} rows, Features: {len(selected_hybrid)}")

        hybrid_pred_df = None
        if len(train_label) > 1000:
            hybrid_ranker = LGBRanker(label_col="label_rank_bin")
            Xh_train = train_feature.select(selected_hybrid).fill_null(0).to_numpy()
            yh_train = train_label.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
            hybrid_train_groups = train_label.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list()
            del train_label, train_feature
            Xh_valid = valid_feature.select(selected_hybrid).fill_null(0).to_numpy() if len(valid_label) >= 200 else None
            yh_valid = valid_label.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32) if len(valid_label) >= 200 else None
            hybrid_valid_groups = valid_label.group_by("date", maintain_order=True).agg(pl.len().alias("cnt"))["cnt"].to_list() if len(valid_label) >= 200 else None
            del valid_label, valid_feature
            gc.collect()

            hybrid_ranker.fit_from_arrays(Xh_train, yh_train, hybrid_train_groups, selected_hybrid,
                                          X_valid=Xh_valid, y_valid=yh_valid, valid_groups=hybrid_valid_groups)
            del Xh_train, yh_train, Xh_valid, yh_valid
            gc.collect()

            hybrid_ranker.save_model("production", "hybrid_model.txt")
            hybrid_pred = hybrid_ranker.predict(latest_feature.select(["symbol", "date"] + selected_hybrid).fill_null(0))
            hybrid_pred_df = hybrid_pred.select(["symbol", "date", "score"])
            self.hybrid_ranker = hybrid_ranker
            self._hybrid_feature_store = hybrid_feature_store

            # V2: Record hybrid model version to registry
            ModelRegistry.record_model_version(
                model_name="hybrid_model",
                metrics={
                    "n_features": len(selected_hybrid),
                    "feature_budget": self.cfg.get("hybrid_feature_budget", 50),
                },
                feature_version=FEATURE_VERSION,
                train_window={"start": self.cfg["hybrid_start"], "end": str(latest_cs_date)},
            )
            ModelRegistry.promote_to_production("hybrid_model")

            logger.info("  Hybrid model saved. Top features:")
            for feat, imp in sorted(hybrid_ranker.feature_importance.items(), key=lambda x: -x[1])[:10]:
                logger.info(f"    {feat:<30} gain={imp:.1f}")
        else:
            logger.warning("  Not enough hybrid training data")
            del train_label, valid_label, train_feature, valid_feature

        del latest_feature
        gc.collect()
        MemoryManager.log_status("after_hybrid_train")
        return hybrid_pred_df, selected_hybrid

    def _normalize_hybrid_features(self, feature_store, selected_features):
        manifest = feature_store.get_manifest()
        if manifest is None:
            logger.error("Hybrid feature store manifest not found")
            return

        group_feats = {}
        for feat in selected_features:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) > 0:
                group_name = matches["group"][0]
                group_feats.setdefault(group_name, []).append(feat)

        normalizer = FeatureNormalization()

        for gi, (group_name, feats) in enumerate(group_feats.items()):
            norm_group_name = f"norm_{group_name}"
            logger.info(f"    [{gi + 1}/{len(group_feats)}] Group '{group_name}' → '{norm_group_name}': {len(feats)} features")
            group_df = feature_store.load_group(group_name, columns=feats)
            if group_df is None:
                continue

            available_feats = [f for f in feats if f in group_df.columns]
            if not available_feats:
                del group_df
                continue

            normalized = normalizer.normalize_chunked(group_df, available_feats, method="cs_winsorize_zscore")
            del group_df
            gc.collect()

            feature_store.save_group(norm_group_name, normalized)
            feature_store.update_manifest(norm_group_name, normalized)
            del normalized
            gc.collect()

    # ================================================================
    # Phase 6: Regime Router
    # ================================================================

    def _phase_regime_router(self, label_df, feature_store, selected_daily, selected_hybrid):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 6: Regime Router")
        logger.info("=" * 80)

        if self.daily_ranker is None:
            logger.warning("  Daily model not available, using default weights")
            return

        ic_return_col = IC_RETURN_COL if IC_RETURN_COL in label_df.columns else "future_return"
        valid_df = label_df.filter(pl.col(ic_return_col).is_not_null())
        if len(valid_df) == 0:
            logger.warning("  No valid return data for regime routing")
            return

        logger.info("  Computing regime-specific IC for daily model (sampled)...")
        sample_dates = sorted(valid_df["date"].unique().to_list())
        if len(sample_dates) > 120:
            rng = np.random.RandomState(42)
            idx = sorted(rng.choice(len(sample_dates), 120, replace=False))
            sample_dates = [sample_dates[i] for i in idx]

        sample_set = set(sample_dates)
        sampled_valid = valid_df.filter(pl.col("date").is_in(sample_set))

        norm_features = feature_store.load_normalized_features(
            selected_daily, label_df=sampled_valid.select(["symbol", "date"])
        )
        if norm_features is None:
            logger.warning("  Cannot load normalized features for regime routing")
            return

        avail_daily = [f for f in selected_daily if f in norm_features.columns]
        missing_daily = [f for f in selected_daily if f not in norm_features.columns]
        if missing_daily:
            logger.info(f"  Filling {len(missing_daily)} missing features with 0 for daily predict")
            norm_features = norm_features.with_columns(
                [pl.lit(0.0).alias(c) for c in missing_daily]
            )
        daily_pred_df = self.daily_ranker.predict(norm_features.select(["symbol", "date"] + selected_daily).fill_null(0))
        daily_pred_with_label = daily_pred_df.join(
            sampled_valid.select(["symbol", "date", ic_return_col, "regime_trend"]),
            on=["symbol", "date"], how="inner"
        )
        daily_ic_by_regime = ResearchCache.vectorized_regime_score_ic(
            daily_pred_with_label, regime_col="regime_trend", score_col="score",
            return_col=ic_return_col, min_stocks=20
        )
        del daily_pred_df, daily_pred_with_label, norm_features, sampled_valid
        gc.collect()

        hybrid_ic_by_regime = {}
        if self.hybrid_ranker is not None and self._hybrid_feature_store is not None:
            logger.info("  Computing regime-specific IC for hybrid model (sampled)...")
            hybrid_from = self.cfg["hybrid_start"]
            from datetime import date as date_cls
            hybrid_since = date_cls.fromisoformat(hybrid_from)
            hybrid_valid = valid_df.filter(pl.col("date") >= hybrid_since)

            hybrid_sample_dates = set(sorted(hybrid_valid["date"].unique().to_list())[-120:])
            hybrid_sample = hybrid_valid.filter(pl.col("date").is_in(hybrid_sample_dates))

            hybrid_norm = self._hybrid_feature_store.load_normalized_features(
                selected_hybrid, label_df=hybrid_sample.select(["symbol", "date"])
            )
            if hybrid_norm is not None:
                avail_hybrid = [f for f in selected_hybrid if f in hybrid_norm.columns]
                missing_hybrid = [f for f in selected_hybrid if f not in hybrid_norm.columns]
                if missing_hybrid:
                    logger.info(f"  Filling {len(missing_hybrid)} missing features with 0 for hybrid predict")
                    hybrid_norm = hybrid_norm.with_columns(
                        [pl.lit(0.0).alias(c) for c in missing_hybrid]
                    )
                hybrid_pred_df = self.hybrid_ranker.predict(
                    hybrid_norm.select(["symbol", "date"] + selected_hybrid).fill_null(0)
                )
                hybrid_pred_with_label = hybrid_pred_df.join(
                    hybrid_sample.select(["symbol", "date", ic_return_col, "regime_trend"]),
                    on=["symbol", "date"], how="inner"
                )
                hybrid_ic_by_regime = ResearchCache.vectorized_regime_score_ic(
                    hybrid_pred_with_label, regime_col="regime_trend", score_col="score",
                    return_col=ic_return_col, min_stocks=20
                )
                del hybrid_pred_df, hybrid_pred_with_label, hybrid_norm, hybrid_sample
            del hybrid_valid
            gc.collect()

        logger.info("\n  Regime-Specific IC:")
        logger.info(f"    {'Regime':<16} {'Daily_IC':>10} {'Hybrid_IC':>10} {'D_weight':>10} {'H_weight':>10}")
        logger.info("    " + "-" * 56)

        regime_weights = {}
        for regime_id, regime_name in REGIME_NAMES.items():
            d_ic = abs(daily_ic_by_regime.get(regime_name, {}).get("ic_mean", 0.01))
            h_ic = abs(hybrid_ic_by_regime.get(regime_name, {}).get("ic_mean", 0.005))

            total_ic = d_ic + h_ic + 1e-10
            d_weight = d_ic / total_ic
            h_weight = h_ic / total_ic

            d_weight = max(0.30, min(0.70, d_weight))
            h_weight = 1.0 - d_weight

            regime_weights[regime_name] = {"daily": round(d_weight, 3), "hybrid": round(h_weight, 3)}

            d_ic_val = daily_ic_by_regime.get(regime_name, {}).get("ic_mean", 0)
            h_ic_val = hybrid_ic_by_regime.get(regime_name, {}).get("ic_mean", 0)
            logger.info(f"    {regime_name:<16} {d_ic_val:>10.4f} {h_ic_val:>10.4f} {d_weight:>10.3f} {h_weight:>10.3f}")

        self.regime_weights = regime_weights

        model_dir = PathGuard.get_project_root() / "storage" / "models" / "regime"
        PathGuard.ensure_dir(model_dir)
        weights_path = model_dir / "regime_weights.json"
        PathGuard.write_bytes(weights_path, json.dumps(regime_weights, indent=2).encode("utf-8"))
        logger.info(f"  Regime weights saved to {weights_path}")

    # ================================================================
    # Phase 7: WalkForward Validation
    # ================================================================

    def _phase_walkforward(self, label_df, feature_store, selected_daily, selected_hybrid):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 7: WalkForward Validation (Dual Model)")
        logger.info("=" * 80)

        all_dates = sorted(label_df["date"].unique().to_list())
        split_idx = int(len(all_dates) * 0.8)
        split_date = all_dates[split_idx]

        logger.info("  Loading normalized features for WalkForward...")
        wf_label = label_df.filter(pl.col("date") < split_date)
        norm_features = feature_store.load_normalized_features(
            selected_daily, label_df=wf_label.select(["symbol", "date"])
        )
        if norm_features is None:
            logger.error("  Cannot load normalized features for WalkForward")
            return

        wf_df = wf_label.join(norm_features, on=["symbol", "date"], how="inner")
        del norm_features, wf_label
        gc.collect()

        avail_daily_wf = [f for f in selected_daily if f in wf_df.columns]
        missing_daily_wf = [f for f in selected_daily if f not in wf_df.columns]
        if missing_daily_wf:
            logger.info(f"  Filling {len(missing_daily_wf)} missing features for WalkForward")
            wf_df = wf_df.with_columns([pl.lit(0.0).alias(c) for c in missing_daily_wf])
            avail_daily_wf = selected_daily
        logger.info(f"  WalkForward features available: {len(avail_daily_wf)}")

        logger.info("\n[1/2] Daily Model WalkForward (%dm/%dm/%dm)..." % (
            self.cfg["daily_wf_train_months"], self.cfg["wf_test_months"], self.cfg["wf_step_months"]))

        daily_wf = WalkForward(
            train_months=self.cfg["daily_wf_train_months"],
            test_months=self.cfg["wf_test_months"],
            step_months=self.cfg["wf_step_months"],
            regime_col="regime_trend",
            label_col="label_rank_bin",
            return_col=IC_RETURN_COL,
            time_decay_halflife=self.cfg["time_decay_halflife"],
        )
        daily_wf.run(wf_df, feature_cols=avail_daily_wf)
        del wf_df
        gc.collect()

        if selected_hybrid and self._hybrid_feature_store is not None:
            logger.info("\n[2/2] Hybrid Model WalkForward (%dm/%dm/%dm)..." % (
                self.cfg["hybrid_wf_train_months"], self.cfg["wf_test_months"], self.cfg["wf_step_months"]))

            from datetime import date as date_cls
            hybrid_since = date_cls.fromisoformat(self.cfg["hybrid_start"])
            hybrid_wf_label = label_df.filter(pl.col("date") >= hybrid_since)

            norm_hybrid = self._hybrid_feature_store.load_normalized_features(
                selected_hybrid, label_df=hybrid_wf_label.select(["symbol", "date"])
            )
            if norm_hybrid is not None:
                avail_hybrid_wf = [f for f in selected_hybrid if f in norm_hybrid.columns]
                hybrid_wf_df = hybrid_wf_label.join(norm_hybrid, on=["symbol", "date"], how="inner")
                del norm_hybrid, hybrid_wf_label

                missing_hybrid_wf = [f for f in selected_hybrid if f not in hybrid_wf_df.columns]
                if missing_hybrid_wf:
                    logger.info(f"  Filling {len(missing_hybrid_wf)} missing features for Hybrid WalkForward")
                    hybrid_wf_df = hybrid_wf_df.with_columns([pl.lit(0.0).alias(c) for c in missing_hybrid_wf])
                    avail_hybrid_wf = selected_hybrid

                hybrid_wf = WalkForward(
                    train_months=self.cfg["hybrid_wf_train_months"],
                    test_months=self.cfg["wf_test_months"],
                    step_months=self.cfg["wf_step_months"],
                    regime_col="regime_trend",
                    label_col="label_rank_bin",
                    return_col=IC_RETURN_COL,
                    time_decay_halflife=self.cfg["time_decay_halflife"],
                )
                hybrid_wf.run(hybrid_wf_df, feature_cols=avail_hybrid_wf)
                del hybrid_wf_df
                gc.collect()

    # ================================================================
    # Phase 8: Ensemble + Predict
    # ================================================================

    def _phase_ensemble(self, latest_df, latest_date, daily_pred, hybrid_pred_df):
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 8: Ensemble + Predict (Regime-Weighted)")
        logger.info("=" * 80)

        # Align scores by symbol using DataFrame joins
        daily_scores = None
        hybrid_scores = None

        if daily_pred is not None and len(daily_pred) > 0:
            daily_scores = daily_pred.select(["symbol", "score"]).rename({"score": "daily_score"})

        if hybrid_pred_df is not None and len(hybrid_pred_df) > 0:
            hybrid_scores = hybrid_pred_df.select(["symbol", "score"]).rename({"score": "hybrid_score"})

        # Build ensemble DataFrame aligned with latest_df
        ensemble_df = latest_df.select(["symbol"])
        if daily_scores is not None:
            ensemble_df = ensemble_df.join(daily_scores, on="symbol", how="left").fill_null(strategy="zero")
        if hybrid_scores is not None:
            ensemble_df = ensemble_df.join(hybrid_scores, on="symbol", how="left").fill_null(strategy="zero")

        if daily_scores is not None and hybrid_scores is not None:
            regime_col = "regime_trend"
            if regime_col in latest_df.columns:
                ensemble_score = self._regime_weighted_ensemble_v2(
                    latest_df, ensemble_df["daily_score"].to_numpy(), ensemble_df["hybrid_score"].to_numpy()
                )
            else:
                d_w = self.cfg["daily_weight"]
                h_w = self.cfg["hybrid_weight"]
                ensemble_score = d_w * ensemble_df["daily_score"].to_numpy() + h_w * ensemble_df["hybrid_score"].to_numpy()
        elif daily_scores is not None:
            ensemble_score = ensemble_df["daily_score"].to_numpy()
        else:
            logger.error("No predictions available")
            return

        logger.info("  Regime weights:")
        for regime_name, weights in self.regime_weights.items():
            logger.info(f"    {regime_name:<16} daily={weights['daily']:.3f} hybrid={weights['hybrid']:.3f}")

        signal_gen = SignalGenerator()
        output_cols = [c for c in ["symbol", "date", "close"] if c in latest_df.columns]
        clean_pred = latest_df.select(output_cols).with_columns(pl.Series("score", ensemble_score))

        # Apply UniverseEngine filter BEFORE generating Top20
        # UniverseEngine now uses MarketStateEngine (raw amount data) instead of cs_df
        from engines.universe.universe_engine import UniverseEngine
        universe = UniverseEngine.build_production_universe(
            target_date=latest_date,
        )
        n_before = len(clean_pred)
        clean_pred = clean_pred.filter(pl.col("symbol").is_in(universe))
        logger.info(f"  UniverseEngine filter: {n_before} → {len(clean_pred)}")

        top20 = signal_gen.generate_top_n(clean_pred, n=20)

        # Alpha Ecology: 风格暴露分析 + 动态分散化
        top20, ecology_report = self._apply_ecology_analysis(top20, latest_df, latest_date)

        signal_gen.save(top20, str(latest_date))

        # Prediction Distribution Diagnostics (use filtered scores)
        filtered_scores = clean_pred["score"].to_numpy()
        self._log_prediction_diagnostics(filtered_scores, top20, latest_date)

        logger.info(f"\n  Top 20 predictions for {latest_date}:")
        for i, row in enumerate(top20.iter_rows(named=True)):
            sym = row.get("symbol", "?")
            score = row.get("score", 0)
            logger.info(f"    {i + 1:>2}. {sym:<10} score={score:.4f}")

    # ================================================================
    # Phase 8.5: Ecology Research (post-ensemble full analysis)
    # ================================================================

    def _phase_ecology_research(self):
        """Run full EcologyResearch analysis after ensemble phase for research outputs."""
        logger.info("\n" + "=" * 80)
        logger.info("PHASE 8.5: Ecology Research (Post-Ensemble Full Analysis)")
        logger.info("=" * 80)

        from engines.ecology_state import EcologyStateCache

        ic_path = PathGuard.get_project_root() / "storage" / "research" / "daily_ic.parquet"
        if not ic_path.exists():
            logger.info("  No IC data available, skipping ecology research")
            return

        try:
            from trainer.research.ecology_research import EcologyResearch

            ic_df = PathGuard.read_parquet(ic_path)

            # Check if ecology analysis needs update
            ic_dates = ic_df["date"].unique().sort().to_list()
            ic_date_range = (str(ic_dates[0]), str(ic_dates[-1])) if ic_dates else None
            features = ic_df["feature"].unique().to_list()

            if not EcologyStateCache.needs_update(ic_date_range, features):
                logger.info("  Ecology state cache is up-to-date, skipping full analysis")
                return

            # Run full 8-step analysis with all IC data
            cs_df = pl.DataFrame()
            results = EcologyResearch.run_full_analysis(ic_df, cs_df, regime_df=None)

            # Save all research outputs
            EcologyResearch.save_research_outputs(results)

            # Save ecology state cache after analysis
            EcologyStateCache.save_after_analysis(results, ic_date_range)

            # Log summary
            decay_reports = results.get("decay_reports", {})
            cluster_reports = results.get("cluster_reports", {})
            style_profiles = results.get("style_profiles", {})
            regime_profiles = results.get("regime_profiles", {})
            behavior_profiles = results.get("behavior_profiles", {})
            corr_profiles = results.get("corr_profiles", {})
            health_profiles = results.get("health_profiles", {})

            n_healthy = sum(1 for p in health_profiles.values() if p.get("health_level") == "healthy")
            n_dead = sum(1 for p in health_profiles.values() if p.get("health_level") == "dead")

            logger.info(f"\n  === Ecology Research Summary ===")
            logger.info(f"  Features analyzed: {len(decay_reports)}")
            logger.info(f"  Decay reports: {len(decay_reports)}")
            logger.info(f"  Cluster reports: {len(cluster_reports)}")
            logger.info(f"  Style profiles: {len(style_profiles)}")
            logger.info(f"  Regime profiles: {len(regime_profiles)}")
            logger.info(f"  Behavior profiles: {len(behavior_profiles)}")
            logger.info(f"  Correlation profiles: {len(corr_profiles)}")
            logger.info(f"  Health profiles: {len(health_profiles)} ({n_healthy} healthy, {n_dead} dead)")
            logger.info(f"  Ecology Research complete")

        except Exception as e:
            logger.warning(f"  Ecology Research failed (non-fatal): {e}")
            import traceback
            traceback.print_exc()

    def _apply_ecology_analysis(self, top20: pl.DataFrame, latest_df: pl.DataFrame,
                                 latest_date) -> tuple:
        """Alpha Ecology分析：风格暴露 + 熵 + 动态分散化"""
        from engines.exposure.exposure_engine import ExposureEngine
        from engines.entropy.entropy_engine import EntropyEngine
        from engines.diversification.diversification_engine import DiversificationEngine

        logger.info("\n  --- Alpha Ecology Analysis ---")

        # 获取当前regime
        regime = "squeeze"
        if "regime_trend" in latest_df.columns:
            regime_map = {0: "squeeze", 1: "strong_trend", 2: "weak_trend",
                         3: "panic", 4: "momentum", 5: "reversal"}
            # 取Top20中最常见的regime
            top20_with_regime = top20.join(
                latest_df.select(["symbol", "regime_trend"]), on="symbol", how="left"
            )
            if "regime_trend" in top20_with_regime.columns:
                mode_regime = top20_with_regime["regime_trend"].mode()
                if len(mode_regime) > 0:
                    regime = regime_map.get(int(mode_regime[0]), "squeeze")

        # 计算风格暴露
        style_exposure = ExposureEngine.compute_style_exposure(top20, latest_df)
        substyle_exposure = ExposureEngine.compute_substyle_exposure(top20, latest_df)

        # 计算风格熵
        entropy_result = EntropyEngine.compute_style_entropy(substyle_exposure)

        # 报告
        logger.info(f"  Regime: {regime}")
        logger.info(f"  Style exposure (substyle):")
        for style, pct in sorted(substyle_exposure.items(), key=lambda x: -abs(x[1])):
            name = {"reversal": "超跌反转", "trend_following": "趋势跟踪",
                    "mean_reversion": "均值回归", "liquidity": "流动性",
                    "momentum": "动量"}.get(style, style)
            logger.info(f"    {name}: {pct:.2f}")
        logger.info(f"  Style exposure (family):")
        for style, pct in sorted(style_exposure.items(), key=lambda x: -abs(x[1])):
            name = {"trend": "趋势", "momentum": "动量",
                    "volatility": "波动", "volume": "成交量"}.get(style, style)
            logger.info(f"    {name}: {pct:.1%}")
        logger.info(f"  Entropy: {entropy_result['normalized_entropy']:.3f} ({entropy_result['concentration_level']})")
        logger.info(f"  Collapse risk: {entropy_result['collapse_risk']}")

        # 检测风格塌缩
        collapse = ExposureEngine.detect_style_collapse(style_exposure, threshold=0.50)
        if collapse["is_collapsed"]:
            logger.warning(f"  ⚠️ 风格塌缩! {collapse['dominant_name']} 占比 {collapse['max_pct']:.1%}")

            # 执行动态分散化
            diversified_top20, div_report = DiversificationEngine.diversify_topn(
                top20, latest_df, regime=regime, n=20
            )

            if diversified_top20.height > 0:
                # 报告分散化效果
                new_exposure = ExposureEngine.compute_substyle_exposure(diversified_top20, latest_df)
                new_entropy = EntropyEngine.compute_style_entropy(new_exposure)

                logger.info(f"  Diversification applied:")
                logger.info(f"    Before: entropy={entropy_result['normalized_entropy']:.3f}")
                logger.info(f"    After:  entropy={new_entropy['normalized_entropy']:.3f}")
                for style, pct in sorted(new_exposure.items(), key=lambda x: -abs(x[1])):
                    name = {"reversal": "超跌反转", "trend_following": "趋势跟踪",
                            "mean_reversion": "均值回归", "liquidity": "流动性",
                            "momentum": "动量"}.get(style, style)
                    logger.info(f"    {name}: {pct:.2f}")

                return diversified_top20, div_report

        ecology_report = {
            "regime": regime,
            "style_exposure": style_exposure,
            "entropy": entropy_result,
            "collapse": collapse,
        }

        return top20, ecology_report

    def _log_prediction_diagnostics(self, scores: np.ndarray, top20: pl.DataFrame, predict_date):
        """Log prediction distribution diagnostics to detect score collapse."""
        scores_clean = scores[~np.isnan(scores)]
        if len(scores_clean) == 0:
            logger.warning("  Prediction diagnostics: all scores are NaN!")
            return

        score_std = float(np.std(scores_clean))
        score_mean = float(np.mean(scores_clean))
        score_min = float(np.min(scores_clean))
        score_max = float(np.max(scores_clean))
        score_range = score_max - score_min

        # Percentile spread
        p10 = float(np.percentile(scores_clean, 10))
        p25 = float(np.percentile(scores_clean, 25))
        p50 = float(np.percentile(scores_clean, 50))
        p75 = float(np.percentile(scores_clean, 75))
        p90 = float(np.percentile(scores_clean, 90))
        iqr = p75 - p25

        # Top-bottom separation
        n = len(scores_clean)
        top20_scores = sorted(scores_clean, reverse=True)[:20]
        bottom20_scores = sorted(scores_clean)[:20]
        top20_mean = float(np.mean(top20_scores))
        bottom20_mean = float(np.mean(bottom20_scores))
        top_bottom_gap = top20_mean - bottom20_mean

        # Entropy (discretized)
        n_bins = 20
        hist, _ = np.histogram(scores_clean, bins=n_bins, density=True)
        hist = hist[hist > 0]
        entropy = -float(np.sum(hist * np.log(hist + 1e-10)))

        # Top20 score spread
        top20_score_std = float(np.std(top20_scores)) if len(top20_scores) > 1 else 0

        logger.info(f"\n  === Prediction Distribution Diagnostics ({predict_date}) ===")
        logger.info(f"    N stocks:         {n}")
        logger.info(f"    Score mean:       {score_mean:.6f}")
        logger.info(f"    Score std:        {score_std:.6f}")
        logger.info(f"    Score range:      [{score_min:.6f}, {score_max:.6f}]")
        logger.info(f"    Score IQR:        {iqr:.6f}")
        logger.info(f"    P10/P25/P50/P75/P90: {p10:.6f} / {p25:.6f} / {p50:.6f} / {p75:.6f} / {p90:.6f}")
        logger.info(f"    Top20 mean:       {top20_mean:.6f}")
        logger.info(f"    Bottom20 mean:    {bottom20_mean:.6f}")
        logger.info(f"    Top-Bottom gap:   {top_bottom_gap:.6f}")
        logger.info(f"    Top20 score std:  {top20_score_std:.6f}")
        logger.info(f"    Score entropy:    {entropy:.4f}")

        # Health check
        if score_std < 1e-4:
            logger.warning("  ⚠ PREDICTION COLLAPSE: score_std < 1e-4, model output is nearly constant!")
        if top_bottom_gap < 1e-4:
            logger.warning("  ⚠ PREDICTION COLLAPSE: top-bottom gap < 1e-4, no cross-sectional separation!")
        if top20_score_std < 1e-5:
            logger.warning("  ⚠ TOP20 COLLAPSE: top20 scores are identical!")
        if score_range > 1e-3 and top_bottom_gap / score_range > 0.1:
            logger.info("  ✓ Prediction distribution looks healthy (good separation)")

    def _regime_weighted_ensemble_v2(self, latest_df, daily_scores, hybrid_scores):
        regime_col = "regime_trend"
        regime_ids = latest_df[regime_col].to_numpy()

        daily_w = np.full(len(regime_ids), self.cfg["daily_weight"])
        hybrid_w = np.full(len(regime_ids), self.cfg["hybrid_weight"])

        for regime_id, regime_name in REGIME_NAMES.items():
            if regime_name in self.regime_weights:
                mask = regime_ids == regime_id
                if mask.any():
                    daily_w[mask] = self.regime_weights[regime_name]["daily"]
                    hybrid_w[mask] = self.regime_weights[regime_name]["hybrid"]

        return daily_w * daily_scores + hybrid_w * hybrid_scores
