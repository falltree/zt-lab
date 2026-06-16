import gc
import json
import time
import ctypes
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from core.logger import Logger
from core.state_manager import StateManager
from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard
from trainer.pipelines.base_pipeline import BasePipeline
from trainer.registry.pipeline_registry import PipelineRegistry
from trainer.loader import (
    load_cs, load_cs_latest, aggregate_min60_yearly,
    classify_features_by_availability, M60_AVAILABLE_SINCE, REGISTERED_FACTORS,
)
from trainer.features.feature_builder import FeatureBuilder
from trainer.features.feature_normalization import FeatureNormalization
from trainer.features.feature_groups import FeatureGroups
from trainer.features.feature_store import FeatureStore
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

logger = Logger.get_logger("train_production_v2", "trainhub")

IC_RETURN_COL = "excess_return_5d"

CONFIG = {
    "daily_start": "2014-01-01",  # 完整日线数据
    "daily_weight": 0.60,
    "hybrid_weight": 0.40,
    "time_decay_halflife": 90,
    "wf_train_months": 18,
    "wf_test_months": 3,
    "wf_step_months": 3,
    "hybrid_wf_train_months": 12,
    "hybrid_wf_test_months": 1,
    "hybrid_wf_step_months": 1,
    "ic_sample_dates": 120,
    "feature_budget": 120,
}

REGIME_WEIGHTS = {
    "bull": {"daily": 0.30, "hybrid": 0.70},
    "bear": {"daily": 0.80, "hybrid": 0.20},
    "sideways": {"daily": 0.60, "hybrid": 0.40},
    "default": {"daily": 0.60, "hybrid": 0.40},
}


def _trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


@PipelineRegistry.register("train_production_v2", layer="production", description="Production v2: date-chunk streaming + norm cache + regime router (strategy-aware)")
class TrainProductionV2Pipeline(BasePipeline):
    name = "train_production_v2"
    layer = "production"

    def __init__(self):
        self.strategy = "production"
        self.cfg = CONFIG.copy()

    def validate_prerequisites(self) -> bool:
        return MemoryManager.check_available("train_production_v2", required_gb=2.0)

    def run(self, **kwargs) -> bool:
        with ExecutionGuard.enter("train_production_v2"):
            t0 = time.time()
            if kwargs.get("strategy"):
                self.strategy = kwargs["strategy"]
            if kwargs.get("config"):
                self.cfg.update(kwargs["config"])

            logger.info("=" * 80)
            logger.info(f"Pipeline: train_production_v2 (strategy={self.strategy})")
            logger.info(f"  Daily: {self.cfg['daily_start']} ~ latest")
            logger.info(f"  M60:   {M60_AVAILABLE_SINCE} ~ latest (hybrid only)")
            logger.info("=" * 80)

            if not self.validate_prerequisites():
                return False

            StateManager.load()

            self._fb = None
            self._all_feats = []
            self._daily_feats = []
            self._m60_feats = []
            self._sel_feats = []
            self._sel_daily = []
            self._sel_m60 = []

            if not self._step1_feature_matrix():
                return False
            if not self._step2_label_store():
                return False
            if not self._step3_norm_store():
                return False
            if not self._step4_research():
                return False
            if not self._step5_model():
                return False

            elapsed = time.time() - t0
            StateManager.set_last_update("trainhub", date.today().isoformat())
            StateManager.save()
            logger.info(f"\n{'='*80}")
            logger.info(f"Pipeline completed in {elapsed:.0f}s ({elapsed/60:.1f}min)")
            logger.info(f"{'='*80}")
            return True

    # ============================================================
    # Step 1: Feature Matrix (date-chunk by year)
    # Each year: load CS → build features → save year_YYYY.parquet
    # ============================================================

    def _step1_feature_matrix(self) -> bool:
        logger.info(f"\n{'='*60}")
        logger.info("STEP 1: Feature Matrix (date-chunk by year)")
        logger.info(f"{'='*60}")

        daily_cs = load_cs("daily", start_date=self.cfg["daily_start"])
        if daily_cs is None:
            return False
        logger.info(f"  CS loaded: {len(daily_cs):,} rows")

        fb = FeatureBuilder(enable_m60_stats=False)
        store = fb.get_store()
        store.cleanup()
        fb.feature_groups = {}

        years = sorted(daily_cs["date"].dt.year().unique().to_list())
        logger.info(f"  {len(years)} years: {years[0]}~{years[-1]}")

        for i, yr in enumerate(years):
            yr_df = daily_cs.filter(pl.col("date").dt.year() == yr)
            logger.info(f"  [{yr}] {len(yr_df):,} rows")

            if i == 0:
                fb.build_streaming(yr_df)
                for gname in fb.feature_groups:
                    src = store.root / gname / "data.parquet"
                    dst = store.root / gname / f"year_{yr}.parquet"
                    if src.exists():
                        src.rename(dst)
            else:
                self._build_year_features(yr_df, fb, store, yr)

            del yr_df
            _trim()

            if (i + 1) % 3 == 0:
                MemoryManager.log_status(f"after {yr}")

        self._fb = fb
        self._all_feats = fb.get_all_feature_cols()
        fc = classify_features_by_availability(self._all_feats)
        self._daily_feats = fc["daily"]
        self._m60_feats = fc["m60"]
        logger.info(f"  Features: {len(self._all_feats)} (daily:{len(self._daily_feats)}, m60:{len(self._m60_feats)})")

        logger.info("  Merging year chunks...")
        for gname in fb.feature_groups:
            parts = []
            gd = store.root / gname
            for f in sorted(gd.glob("year_*.parquet")):
                try:
                    parts.append(PathGuard.read_parquet(f))
                except Exception:
                    pass
            if parts:
                combined = pl.concat(parts)
                del parts
                store.save_group(gname, combined)
                store.update_manifest(gname, combined)
                del combined
                _trim()
                logger.info(f"  Merged {gname}")

        del daily_cs
        _trim()
        MemoryManager.log_status("after Step 1")
        return True

    def _build_year_features(self, yr_df, fb, store, yr):
        from trainer.events.event_engine import EventEngine
        from trainer.features.cross_sectional_features import CrossSectionalFeatures
        from trainer.features.signal_features import SignalFeatures
        from trainer.features.cs_alpha_features import CrossSectionalAlphaFeatures

        yr_df = yr_df.sort(["symbol", "date"])
        fcols = [c for c in REGISTERED_FACTORS if c in yr_df.columns]
        gd = lambda g: store.root / g
        PathGuard.ensure_dir(gd("raw_factors"))
        PathGuard.ensure_dir(gd("events"))
        PathGuard.ensure_dir(gd("signals"))
        PathGuard.ensure_dir(gd("cross_sectional"))
        PathGuard.ensure_dir(gd("decay"))
        PathGuard.ensure_dir(gd("interactions"))
        PathGuard.ensure_dir(gd("cs_alpha"))

        if "raw_factors" in fb.feature_groups:
            cols = [c for c in fb.feature_groups["raw_factors"] if c in yr_df.columns]
            if cols:
                PathGuard.write_parquet(yr_df.select(["symbol", "date"] + cols), gd("raw_factors") / f"year_{yr}.parquet")

        if "events" in fb.feature_groups:
            ev = EventEngine()
            df_ev = ev.generate(yr_df)
            ecols = [c for c in df_ev.columns if c.startswith("ev_")]
            if ecols:
                PathGuard.write_parquet(df_ev.select(["symbol", "date"] + ecols), gd("events") / f"year_{yr}.parquet")
            del df_ev

        if "signals" in fb.feature_groups:
            sig = SignalFeatures()
            df_sig = sig.build(yr_df)
            scols = sig.get_signal_columns(df_sig)
            if scols:
                PathGuard.write_parquet(df_sig.select(["symbol", "date"] + scols), gd("signals") / f"year_{yr}.parquet")
            del df_sig

        if "cross_sectional" in fb.feature_groups:
            cs = CrossSectionalFeatures()
            cs_names = fb.feature_groups["cross_sectional"]
            df_ym = yr_df.select(["symbol", "date"] + fcols).with_columns(
                pl.col("date").cast(pl.Utf8).str.slice(0, 7).alias("_ym")
            )
            chunks = []
            for ym in sorted(df_ym["_ym"].unique().to_list()):
                ch = df_ym.filter(pl.col("_ym") == ym).drop("_ym")
                ch_cs = cs.build(ch, factor_cols=fcols)
                exist = [c for c in cs_names if c in ch_cs.columns]
                chunks.append(ch_cs.select(["symbol", "date"] + exist))
                del ch, ch_cs
            del df_ym
            if chunks:
                PathGuard.write_parquet(pl.concat(chunks), gd("cross_sectional") / f"year_{yr}.parquet")
                del chunks

        if "decay" in fb.feature_groups:
            dnames = fb.feature_groups["decay"]
            exprs = []
            for c in fcols:
                for w in fb.decay_windows:
                    n = f"decay_{c}_{w}"
                    if n in dnames:
                        exprs.append(pl.col(c).rolling_mean(window_size=w).over("symbol").alias(n))
            if exprs:
                df_d = yr_df.select(["symbol", "date"] + fcols).with_columns(exprs)
                exist = [c for c in dnames if c in df_d.columns]
                PathGuard.write_parquet(df_d.select(["symbol", "date"] + exist), gd("decay") / f"year_{yr}.parquet")
                del df_d

        if "interactions" in fb.feature_groups:
            inames = fb.feature_groups["interactions"]
            avail = set(yr_df.columns)
            exprs = []
            icols = set()
            for ca, cb in fb.interaction_pairs:
                if ca in avail and cb in avail:
                    nd = f"inter_{ca}_{cb}_diff"
                    nr = f"inter_{ca}_{cb}_ratio"
                    if nd in inames:
                        exprs.append((pl.col(ca) - pl.col(cb)).alias(nd))
                        icols.update([ca, cb])
                    if nr in inames:
                        exprs.append((pl.col(ca) / (pl.col(cb) + 1e-10)).alias(nr))
            if exprs:
                df_i = yr_df.select(["symbol", "date"] + list(icols)).with_columns(exprs)
                exist = [c for c in inames if c in df_i.columns]
                PathGuard.write_parquet(df_i.select(["symbol", "date"] + exist), gd("interactions") / f"year_{yr}.parquet")
                del df_i

        if "cs_alpha" in fb.feature_groups:
            csa = CrossSectionalAlphaFeatures()
            anames = fb.feature_groups["cs_alpha"]
            if anames:
                need = [c for c in ["symbol", "date", "close"] + fcols if c in yr_df.columns]
                df_s = yr_df.select(need).with_columns(
                    pl.col("date").cast(pl.Utf8).str.slice(0, 7).alias("_ym")
                )
                chunks = []
                for ym in sorted(df_s["_ym"].unique().to_list()):
                    ch = df_s.filter(pl.col("_ym") == ym).drop("_ym")
                    ch_a = csa.build(ch)
                    exist = [c for c in anames if c in ch_a.columns]
                    if exist:
                        chunks.append(ch_a.select(["symbol", "date"] + exist))
                    del ch, ch_a
                del df_s
                if chunks:
                    PathGuard.write_parquet(pl.concat(chunks), gd("cs_alpha") / f"year_{yr}.parquet")
                    del chunks

        gc.collect()

    # ============================================================
    # Step 2: Label Store (lightweight, only labels + regime)
    # ============================================================

    def _step2_label_store(self) -> bool:
        logger.info(f"\n{'='*60}")
        logger.info("STEP 2: Label Store")
        logger.info(f"{'='*60}")

        daily_cs = load_cs("daily", start_date=self.cfg["daily_start"])
        if daily_cs is None:
            return False

        if "close" not in daily_cs.columns:
            from trainer.loader import _load_close_from_raw
            close_df = _load_close_from_raw(start_date=self.cfg["daily_start"])
            if close_df is not None:
                daily_cs = daily_cs.join(close_df, on=["symbol", "date"], how="left")
                del close_df

        logger.info("  Labels...")
        le = LabelEngineering(close_col="close")
        daily_cs = le.build_all_labels(daily_cs)
        daily_cs = daily_cs.filter(pl.col("future_return_5d").is_not_null())

        logger.info("  Regime...")
        rf = RegimeFeatures()
        daily_cs = rf.build(daily_cs)
        rf.save_model()

        lcols = ["symbol", "date", "close", "regime_trend", "regime_vol", "regime_liquidity",
                 "label_rank_bin", IC_RETURN_COL, "future_return_1d", "future_return_5d", "future_return_10d"]
        lcols = [c for c in lcols if c in daily_cs.columns]
        ldf = daily_cs.select(lcols)

        store = self._fb.get_store()
        store.save_group("labels", ldf)
        store.update_manifest("labels", ldf)
        logger.info(f"  Labels saved: {len(ldf):,} rows")

        rcols = rf.get_regime_columns(daily_cs)
        rfeat = [c for c in rcols if c not in self._all_feats and c not in {"regime_trend", "regime_vol", "regime_liquidity"}]
        if rfeat:
            self._all_feats.extend(rfeat)
            self._daily_feats.extend(rfeat)
            self._fb.feature_groups["regime_features"] = rfeat
            rg = daily_cs.select(["symbol", "date"] + rfeat)
            store.save_group("regime_features", rg)
            store.update_manifest("regime_features", rg)
            del rg

        del daily_cs, ldf
        _trim()
        MemoryManager.log_status("after Step 2")
        return True

    # ============================================================
    # Step 3: Norm Store (normalize by group, by year chunk)
    # ============================================================

    def _step3_norm_store(self) -> bool:
        logger.info(f"\n{'='*60}")
        logger.info("STEP 3: Norm Store (by group, by year)")
        logger.info(f"{'='*60}")

        store = self._fb.get_store()
        norm = FeatureNormalization()

        for gname in list(self._fb.feature_groups.keys()):
            logger.info(f"  Normalizing {gname}...")
            gdf = store.load_group(gname)
            if gdf is None or gdf.is_empty():
                continue

            fcols = [c for c in gdf.columns if c not in {"symbol", "date"}]
            logger.info(f"  {gname}: {len(gdf):,} rows, {len(fcols)} features")

            ndf = norm.normalize_chunked(gdf, fcols, method="cs_winsorize_zscore")
            del gdf
            _trim()

            ngname = f"norm_{gname}"
            store.save_group(ngname, ndf)
            store.update_manifest(ngname, ndf)
            logger.info(f"  Saved {ngname}: {len(ndf):,} rows")
            del ndf
            _trim()

        MemoryManager.log_status("after Step 3")
        return True

    # ============================================================
    # Step 4: Research (IC → feature selection → lock)
    # ============================================================

    def _step4_research(self) -> bool:
        logger.info(f"\n{'='*60}")
        logger.info("STEP 4: Research (IC → Selection → Lock)")
        logger.info(f"{'='*60}")

        research = ResearchCache()
        store = self._fb.get_store()

        ldf = store.load_group("labels")
        if ldf is None:
            return False
        ic_col = IC_RETURN_COL if IC_RETURN_COL in ldf.columns else "future_return_5d"
        ic_base = ldf.select(["symbol", "date", ic_col])
        del ldf
        gc.collect()

        logger.info("  Daily IC Matrix...")
        ic_df = research.compute_daily_ic_matrix_streaming(
            ic_base, store, self._all_feats,
            return_col=ic_col, n_sample_dates=self.cfg["ic_sample_dates"],
        )
        del ic_base
        _trim()

        fstats = research.compute_feature_stats()
        n_sig = fstats.filter(pl.col("is_significant")).height if not fstats.is_empty() else 0
        logger.info(f"  {len(fstats)} features, {n_sig} significant")

        research.compute_regime_ic("regime_trend")
        ic_res = research.get_ic_results_dict()

        fg = FeatureGroups()
        fam_feats = fg.build_groups_from_manifest(self._all_feats)
        fa = FamilyAllocator(total_budget=self.cfg["feature_budget"])
        sel, alloc = fa.allocate(fam_feats, ic_res)

        logger.info("  Leakage check...")
        lc = LeakageCheck()
        for gname in list(self._fb.feature_groups.keys()):
            ngname = f"norm_{gname}"
            ng = store.load_group(ngname)
            if ng is not None:
                gf = [f for f in sel if f in ng.columns]
                if gf:
                    issues = lc.check_dataframe(ng, gf)
                    for cat, cols in issues.items():
                        if cols:
                            sel = [f for f in sel if f not in cols]
                del ng

        self._sel_feats = sel
        self._sel_daily = [f for f in sel if f in self._daily_feats]
        self._sel_m60 = [f for f in sel if f in self._m60_feats]
        logger.info(f"  Selected: {len(sel)} (daily:{len(self._sel_daily)}, m60:{len(self._sel_m60)})")

        self._save_locked()
        research.save()

        del ic_df, fstats
        _trim()
        MemoryManager.log_status("after Step 4")
        return True

    def _save_locked(self):
        rd = PathGuard.get_project_root() / "storage" / "research" / "selected_features"
        PathGuard.ensure_dir(rd)
        PathGuard.write_bytes(rd / "daily_selected.txt", "\n".join(self._sel_daily).encode())
        PathGuard.write_bytes(rd / "hybrid_selected.txt", "\n".join(self._sel_m60).encode())
        PathGuard.write_bytes(rd / "all_selected.txt", "\n".join(self._sel_feats).encode())
        md = PathGuard.get_model_path(self.strategy)
        PathGuard.ensure_dir(md)
        PathGuard.write_bytes(md / "feature_manifest.json", json.dumps({
            "selected_features": self._sel_feats,
            "daily_features": self._sel_daily,
            "m60_features": self._sel_m60,
            "daily_start": self.cfg["daily_start"],
            "m60_start": M60_AVAILABLE_SINCE,
            "strategy": self.strategy,
        }, indent=2, default=str).encode())
        logger.info(f"  Locked features saved (strategy={self.strategy})")

    # ============================================================
    # Step 5: Model Layer (daily + hybrid + regime router + predict)
    # Load norm features + labels → slim join → numpy → train
    # ============================================================

    def _step5_model(self) -> bool:
        logger.info(f"\n{'='*60}")
        logger.info("STEP 5: Model Layer (Training ONLY)")
        logger.info(f"{'='*60}")
        logger.info("  Note: Production prediction will be done via 'predict_latest' pipeline")

        store = self._fb.get_store()

        logger.info("  Loading labels...")
        ldf = store.load_group("labels")
        if ldf is None:
            return False
        lcols = ["symbol", "date", "regime_trend", "label_rank_bin", IC_RETURN_COL]
        lcols = [c for c in lcols if c in ldf.columns]
        slim_l = ldf.select(lcols)
        del ldf
        gc.collect()

        logger.info("  Loading norm features (by group, slim join)...")
        norm_parts = []
        for gname in self._fb.feature_groups:
            ngname = f"norm_{gname}"
            ng = store.load_group(ngname)
            if ng is None:
                continue
            gf = [f for f in self._sel_feats if f in ng.columns]
            if gf:
                norm_parts.append(ng.select(["symbol", "date"] + gf))
            del ng
            gc.collect()

        if not norm_parts:
            logger.error("No norm features loaded")
            return False

        ndf = norm_parts[0]
        for p in norm_parts[1:]:
            ndf = ndf.join(p, on=["symbol", "date"], how="inner")
        del norm_parts
        gc.collect()

        avail_sel = [f for f in self._sel_feats if f in ndf.columns]
        logger.info(f"  Norm features: {len(avail_sel)}/{len(self._sel_feats)}")

        logger.info("  Joining labels + features...")
        tdf = slim_l.join(ndf.select(["symbol", "date"] + avail_sel), on=["symbol", "date"], how="inner")
        del slim_l, ndf
        _trim()
        MemoryManager.log_status("after training table join")

        if "label_rank_bin" not in tdf.columns:
            rl = RankLabel()
            tdf = rl.build(tdf)

        ol = OnlineLearning(recent_weight=1.0, decay_halflife_days=self.cfg.get("time_decay_halflife", 90))
        tdf = ol.compute_sample_weights(tdf)

        dates = sorted(tdf["date"].unique().to_list())
        sp = dates[int(len(dates) * 0.8)]
        latest = dates[-1]

        train = tdf.filter(pl.col("date") < sp)
        valid = tdf.filter(pl.col("date") >= sp)
        latest_df = tdf.filter(pl.col("date") == latest)

        # --- Build full training DF for WalkForward ---
        wf_full_df = tdf.clone()
        del tdf
        gc.collect()
        logger.info(f"  Split {sp}: train={len(train):,}, valid={len(valid):,}")

        # --- Daily Model ---
        logger.info("\n  [A] Daily Long-term Model...")
        avail_d = [f for f in self._sel_daily if f in train.columns]
        Xt = train.select(avail_d).fill_null(0).to_numpy().astype(np.float32)
        yt = train.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
        tg = train.group_by("date", maintain_order=True).agg(pl.len().alias("c"))["c"].to_list()
        Xv = valid.select(avail_d).fill_null(0).to_numpy().astype(np.float32)
        yv = valid.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
        vg = valid.group_by("date", maintain_order=True).agg(pl.len().alias("c"))["c"].to_list()

        dr = LGBRanker(label_col="label_rank_bin")
        dr.fit_from_arrays(Xt, yt, tg, avail_d, X_valid=Xv, y_valid=yv, valid_groups=vg)
        del Xt, yt, Xv, yv
        dr.save_model(self.strategy, "daily_model.txt")
        bi = dr.model.best_iteration if hasattr(dr.model, 'best_iteration') else 'N/A'
        logger.info(f"  Daily: {len(avail_d)} feats, best_iter={bi}")
        for f, i in list(dr.get_feature_importance(top_n=10).items()):
            logger.info(f"    {f}: {i:.1f}")
        del dr
        _trim()

        # --- Daily WalkForward ---
        logger.info("\n  [A2] Daily Full WalkForward...")
        wf = WalkForward(
            train_months=self.cfg.get("wf_train_months", 18),
            test_months=self.cfg.get("wf_test_months", 3),
            step_months=self.cfg.get("wf_step_months", 3),
            regime_col="regime_trend", label_col="label_rank_bin",
            return_col=IC_RETURN_COL,
            time_decay_halflife=self.cfg.get("time_decay_halflife", 90),
        )
        wf.run(wf_full_df, feature_cols=avail_d)
        _trim()

        # --- Hybrid Model ---
        logger.info("\n  [B] Hybrid Short-term Model...")
        from datetime import date as dc
        m60s = dc.fromisoformat(M60_AVAILABLE_SINCE)

        m60_agg = aggregate_min60_yearly()
        m60_slim = None
        m60_keep = []
        if m60_agg is not None and not m60_agg.is_empty():
            m60_all = [c for c in m60_agg.columns if c.startswith("m60_")]
            m60_keep = [c for c in m60_all if c in self._sel_m60] or m60_all[:30]
            m60_slim = m60_agg.select(["symbol", "date"] + m60_keep)
            del m60_agg
            gc.collect()

        hybrid_available = False
        hybrid_feature_cols = []
        if m60_slim is not None:
            # Join m60 features to train/valid/wf_full
            ht = train.join(m60_slim, on=["symbol", "date"], how="left")
            hv = valid.join(m60_slim, on=["symbol", "date"], how="left")
            hybrid_wf_df = wf_full_df.join(m60_slim, on=["symbol", "date"], how="left")

            if len(ht) > 1000:
                hf = avail_d + m60_keep
                ahf = [f for f in hf if f in ht.columns]
                hybrid_feature_cols = ahf
                Xht = ht.select(ahf).fill_null(0).to_numpy().astype(np.float32)
                yht = ht.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
                htg = ht.group_by("date", maintain_order=True).agg(pl.len().alias("c"))["c"].to_list()
                del ht
                Xhv = yhv = hvg = None
                if len(hv) >= 200:
                    Xhv = hv.select(ahf).fill_null(0).to_numpy().astype(np.float32)
                    yhv = hv.select("label_rank_bin").fill_null(0).to_numpy().flatten().astype(np.int32)
                    hvg = hv.group_by("date", maintain_order=True).agg(pl.len().alias("c"))["c"].to_list()
                del hv

                hr = LGBRanker(label_col="label_rank_bin")
                hr.fit_from_arrays(Xht, yht, htg, ahf, X_valid=Xhv, y_valid=yhv, valid_groups=hvg)
                del Xht, yht, Xhv, yhv
                hr.save_model(self.strategy, "hybrid_model.txt")
                bih = hr.model.best_iteration if hasattr(hr.model, 'best_iteration') else 'N/A'
                logger.info(f"  Hybrid: {len(ahf)} feats, best_iter={bih}")
                for f, i in list(hr.get_feature_importance(top_n=10).items()):
                    logger.info(f"    {f}: {i:.1f}")
                del hr
                hybrid_available = True

                # --- Hybrid Short WalkForward ---
                logger.info("\n  [B2] Hybrid Short WalkForward (12m train / 1m test)...")
                hybrid_wf_df_filtered = hybrid_wf_df.filter(pl.col("date") >= m60s)
                if len(hybrid_wf_df_filtered) > 5000:
                    hwf = WalkForward(
                        train_months=self.cfg.get("hybrid_wf_train_months", 12),
                        test_months=self.cfg.get("hybrid_wf_test_months", 1),
                        step_months=self.cfg.get("hybrid_wf_step_months", 1),
                        regime_col="regime_trend", label_col="label_rank_bin",
                        return_col=IC_RETURN_COL,
                        time_decay_halflife=self.cfg.get("time_decay_halflife", 90),
                    )
                    hwf.run(hybrid_wf_df_filtered, feature_cols=hybrid_feature_cols)
                del hybrid_wf_df, hybrid_wf_df_filtered
                _trim()
            else:
                logger.warning("  Hybrid skipped (too few data)")
                del ht, hv, hybrid_wf_df
        else:
            logger.warning("  Hybrid skipped (no m60 data)")

        if m60_slim is not None:
            del m60_slim
        del wf_full_df
        _trim()

        # --- Save Model Meta ---
        logger.info("\n  [C] Saving model metadata...")
        self._save_model_meta(avail_d, m60_keep if hybrid_available else [])

        logger.info("\n  Training complete! Run 'trainhub predict_latest' for production prediction.")
        return True

    def _regime_router(self, df, preds):
        if len(preds) < 2:
            return self.cfg.get("daily_weight", 0.60), self.cfg.get("hybrid_weight", 0.40)
        if "regime_trend" not in df.columns:
            return self.cfg.get("daily_weight", 0.60), self.cfg.get("hybrid_weight", 0.40)
        rv = df["regime_trend"].mode().to_list()
        rv = rv[0] if rv else 0
        from trainer.regime.regime_features import REGIME_NAMES
        rn = REGIME_NAMES.get(rv, "default")
        rk = "bull" if rn in ("strong_trend", "momentum") else "bear" if rn in ("panic", "squeeze") else "sideways" if rn in ("weak_trend", "reversal") else "default"
        w = REGIME_WEIGHTS[rk]
        logger.info(f"  Regime: {rn} → {rk} → daily={w['daily']:.1f}/hybrid={w['hybrid']:.1f}")
        return w["daily"], w["hybrid"]

    def _save_model_meta(self, daily_feats, hybrid_feats):
        md = PathGuard.get_model_path(self.strategy)
        PathGuard.ensure_dir(md)
        meta = {
            "model_version": "1.0",
            "strategy": self.strategy,
            "daily_features": daily_feats,
            "hybrid_features": hybrid_feats,
            "selected_features": self._sel_feats,
            "config": self.cfg,
            "daily_start": self.cfg["daily_start"],
            "m60_start": M60_AVAILABLE_SINCE,
            "regime_weights": REGIME_WEIGHTS,
            "created_date": date.today().isoformat(),
        }
        PathGuard.write_bytes(md / "feature_manifest.json", json.dumps(meta, indent=2, default=str).encode())
        logger.info(f"  Model meta saved: {len(daily_feats)} daily, {len(hybrid_feats)} hybrid (strategy={self.strategy})")

    def _save_snapshot(self, pdf, pd, dw, hw):
        sd = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
        PathGuard.ensure_dir(sd)
        sc = [c for c in ["symbol", "date", "score", "close", "regime_trend"] if c in pdf.columns]
        pdf = pdf.with_columns(pl.col("score").rank(descending=True).over("date").alias("rank"))
        sc2 = sc + ["rank"]
        PathGuard.write_parquet(pdf.select([c for c in sc2 if c in pdf.columns]), sd / f"{pd}.parquet")
        PathGuard.write_bytes(sd / f"{pd}.meta.json", json.dumps({
            "predict_date": str(pd), "daily_weight": dw, "hybrid_weight": hw, "n_stocks": len(pdf),
        }, indent=2).encode())
