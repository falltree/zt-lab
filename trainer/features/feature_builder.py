import gc
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from trainer.loader import REGISTERED_FACTORS
from trainer.events.event_engine import EventEngine
from trainer.intraday.daily_aggregation_engine import DailyAggregationEngine
from trainer.features.cross_sectional_features import CrossSectionalFeatures
from trainer.features.signal_features import SignalFeatures
from trainer.features.cs_alpha_features import CrossSectionalAlphaFeatures
from trainer.features.feature_store import FeatureStore
from core.path_guard import PathGuard
from trainer.features.feature_derivation import FeatureDerivation
from trainer.utils.memory_manager import MemoryManager
from engines.diversification.diversification_engine import DiversificationEngine

logger = Logger.get_logger("feature_builder", "trainhub")


class FeatureBuilder:

    def __init__(
        self,
        enable_raw_factors: bool = True,
        enable_m60_stats: bool = True,
        enable_events: bool = True,
        enable_cs_features: bool = True,
        enable_decay: bool = True,
        enable_interactions: bool = True,
        enable_signals: bool = True,
        enable_derivation: bool = True,
        enable_context_interactions: bool = True,
        decay_windows: List[int] = None,
        interaction_pairs: List[tuple] = None,
        store_root: str = None,
    ):
        self.enable_raw_factors = enable_raw_factors
        self.enable_m60_stats = enable_m60_stats
        self.enable_events = enable_events
        self.enable_cs_features = enable_cs_features
        self.enable_decay = enable_decay
        self.enable_interactions = enable_interactions
        self.enable_signals = enable_signals
        self.enable_derivation = enable_derivation
        self.enable_context_interactions = enable_context_interactions
        self.decay_windows = decay_windows or [5, 10, 20]
        self.interaction_pairs = interaction_pairs or [
            ("vol", "mavol35"),
            ("dif", "dea"),
            ("pdi", "mdi"),
            ("k", "d"),
            ("rsi1", "adx"),
            ("cci", "adx"),
            ("bb", "band_width"),
            ("adtm", "vol"),
        ]

        self._event_engine = EventEngine()
        self._intraday_engine = DailyAggregationEngine()
        self._cs_features = CrossSectionalFeatures()
        self._cs_alpha_features = CrossSectionalAlphaFeatures()
        self._signal_features = SignalFeatures()
        self._derivation = FeatureDerivation()
        self._store = FeatureStore(root_dir=store_root)

        self.feature_groups: Dict[str, List[str]] = {}

    def build(self, df: pl.DataFrame) -> pl.DataFrame:
        logger.info("Building feature matrix (in-memory mode)...")
        df = df.sort(["symbol", "date"])
        self.feature_groups = {}

        if self.enable_raw_factors:
            df = self._add_raw_factor_group(df)
        if self.enable_m60_stats:
            df = self._add_m60_group(df)
        if self.enable_events:
            df = self._add_event_group(df)
        if self.enable_signals:
            df = self._add_signal_group(df)
        if self.enable_cs_features:
            df = self._add_cs_group(df)
        if self.enable_decay:
            df = self._add_decay_group(df)
        if self.enable_interactions:
            df = self._add_interaction_group(df)
        df = self._add_cs_alpha_group(df)
        if self.enable_derivation:
            df = self._add_derivation_group(df)
        df = self._add_ecology_group(df)

        total_features = sum(len(v) for v in self.feature_groups.values())
        logger.info(f"Feature matrix built: {total_features} features in {len(self.feature_groups)} groups")
        return df

    def _add_raw_factor_group(self, df: pl.DataFrame) -> pl.DataFrame:
        raw_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        self.feature_groups["raw_factors"] = raw_cols
        logger.info(f"  raw_factors: {len(raw_cols)} features")
        return df

    def _add_m60_group(self, df: pl.DataFrame) -> pl.DataFrame:
        m60_cols = [c for c in df.columns if c.startswith("m60_")]
        self.feature_groups["m60_stats"] = m60_cols
        logger.info(f"  m60_stats: {len(m60_cols)} features")
        return df

    def _add_event_group(self, df: pl.DataFrame) -> pl.DataFrame:
        df = self._event_engine.generate(df)
        ev_cols = [c for c in df.columns if c.startswith("ev_")]
        self.feature_groups["events"] = ev_cols
        logger.info(f"  events: {len(ev_cols)} features")
        return df

    def _add_signal_group(self, df: pl.DataFrame) -> pl.DataFrame:
        df = self._signal_features.build(df)
        sig_cols = self._signal_features.get_signal_columns(df)
        self.feature_groups["signals"] = sig_cols
        logger.info(f"  signals: {len(sig_cols)} features")
        return df

    def _add_cs_group(self, df: pl.DataFrame) -> pl.DataFrame:
        factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        df = self._cs_features.build(df, factor_cols=factor_cols)
        cs_cols = self._cs_features.get_cs_columns(factor_cols)
        existing_cs = [c for c in cs_cols if c in df.columns]
        self.feature_groups["cross_sectional"] = existing_cs
        logger.info(f"  cross_sectional: {len(existing_cs)} features")
        return df

    def _add_decay_group(self, df: pl.DataFrame) -> pl.DataFrame:
        factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        exprs = []
        decay_cols = []
        for col in factor_cols:
            for w in self.decay_windows:
                name = f"decay_{col}_{w}"
                exprs.append(pl.col(col).rolling_mean(window_size=w).over("symbol").alias(name))
                decay_cols.append(name)

        if exprs:
            df = df.with_columns(exprs)
        self.feature_groups["decay"] = decay_cols
        gc.collect()
        logger.info(f"  decay: {len(decay_cols)} features")
        return df

    def _add_interaction_group(self, df: pl.DataFrame) -> pl.DataFrame:
        available = set(df.columns)
        exprs = []
        interaction_cols = []

        for col_a, col_b in self.interaction_pairs:
            if col_a in available and col_b in available:
                name_diff = f"inter_{col_a}_{col_b}_diff"
                exprs.append((pl.col(col_a) - pl.col(col_b)).alias(name_diff))
                interaction_cols.append(name_diff)

                name_ratio = f"inter_{col_a}_{col_b}_ratio"
                exprs.append((pl.col(col_a) / (pl.col(col_b) + 1e-10)).alias(name_ratio))
                interaction_cols.append(name_ratio)

        if exprs:
            df = df.with_columns(exprs)
        self.feature_groups["interactions"] = interaction_cols
        gc.collect()
        logger.info(f"  interactions: {len(interaction_cols)} features")
        return df

    def _add_cs_alpha_group(self, df: pl.DataFrame) -> pl.DataFrame:
        df = self._cs_alpha_features.build(df)
        alpha_cols = self._cs_alpha_features.get_feature_columns(df)
        if not alpha_cols:
            self.feature_groups["cs_alpha"] = []
            return df

        self.feature_groups["cs_alpha"] = alpha_cols
        gc.collect()
        logger.info(f"  cs_alpha: {len(alpha_cols)} features")
        return df

    def _add_ecology_group(self, df: pl.DataFrame) -> pl.DataFrame:
        """Alpha Ecology特征组 - 风格强度/多样性/反转信号"""
        df = DiversificationEngine.compute_ecology_features(df)
        eco_cols = [c for c in df.columns if c.startswith("eco_")]
        self.feature_groups["alpha_ecology"] = eco_cols
        gc.collect()
        logger.info(f"  alpha_ecology: {len(eco_cols)} features")
        return df

    def _add_derivation_group(self, df: pl.DataFrame) -> pl.DataFrame:
        MemoryManager.log_status("derivation")
        factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        df = self._derivation.derive_all(df, factor_cols=factor_cols)
        for group_name, cols in self._derivation.derived_groups.items():
            self.feature_groups[f"derivation_{group_name}"] = cols
        gc.collect()
        return df

    def _stream_derivation_features(self, df: pl.DataFrame):
        MemoryManager.log_status("derivation")
        factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]

        needed_cols = ["symbol", "date"] + factor_cols
        industry_map_path = PathGuard.get_meta_path("industry_map.parquet")
        concept_map_path = PathGuard.get_meta_path("concept_map.parquet")

        has_industry = industry_map_path.exists()
        has_concept = concept_map_path.exists()

        if has_industry:
            industry_map = PathGuard.read_parquet(industry_map_path)
            industry_per_symbol = industry_map.group_by("symbol").agg(
                pl.col("sector_code").first().alias("industry_code")
            ).select(["symbol", "industry_code"])
            df = df.join(industry_per_symbol, on="symbol", how="left")
            del industry_map, industry_per_symbol

        if has_concept:
            concept_map = PathGuard.read_parquet(concept_map_path)
            concept_per_symbol = concept_map.group_by("symbol").agg(
                pl.col("sector_code").first().alias("primary_concept")
            ).select(["symbol", "primary_concept"])
            df = df.join(concept_per_symbol, on="symbol", how="left")
            del concept_map, concept_per_symbol

        context_cols_to_load = []
        context_dir = PathGuard.get_project_root() / "storage" / "context"
        if context_dir.exists():
            for ctx_type in ["index", "industry", "concept"]:
                ctx_path = context_dir / ctx_type / "daily"
                if ctx_path.exists():
                    context_cols_to_load.append(ctx_type)

        if context_cols_to_load:
            for ctx_type in context_cols_to_load:
                ctx_df = self._load_context_chunked(ctx_type, df)
                if ctx_df is not None and not ctx_df.is_empty():
                    df = df.join(ctx_df, on=["symbol", "date"], how="left")
                    del ctx_df
                    gc.collect()

        df = self._derivation.derive_all(df, factor_cols=factor_cols)

        for group_name, cols in self._derivation.derived_groups.items():
            if not cols:
                continue
            store_group_name = f"derivation_{group_name}"
            self.feature_groups[store_group_name] = cols
            group_df = df.select(["symbol", "date"] + [c for c in cols if c in df.columns])
            self._store.save_group(store_group_name, group_df)
            self._store.update_manifest(store_group_name, group_df)
            del group_df
            gc.collect()
            logger.info(f"  {store_group_name}: {len(cols)} features saved")

    def _load_context_chunked(self, ctx_type: str, df: pl.DataFrame) -> Optional[pl.DataFrame]:
        ctx_base = PathGuard.get_project_root() / "storage" / "context" / ctx_type / "daily"
        if not ctx_base.exists():
            return None

        parts = sorted([d for d in ctx_base.iterdir() if d.is_dir() and d.name.startswith("year=")])
        if not parts:
            return None

        filter_dates = set(df["date"].unique().to_list())

        chunks = []
        for part in parts:
            month_parts = sorted([d for d in part.iterdir() if d.is_dir() and d.name.startswith("month=")])
            for mp in month_parts:
                parquet_file = mp / "data.parquet"
                if not parquet_file.exists():
                    continue
                try:
                    lf = pl.scan_parquet(str(parquet_file))
                    lf = lf.filter(pl.col("date").is_in(filter_dates))
                    chunk = lf.collect(streaming=True)
                    if not chunk.is_empty():
                        chunks.append(chunk)
                    del chunk
                except Exception:
                    continue

        if not chunks:
            return None

        result = pl.concat(chunks)
        del chunks
        gc.collect()
        return result

    def build_streaming(self, df: pl.DataFrame) -> FeatureStore:
        logger.info("=" * 60)
        logger.info("Building features (STREAMING mode)")
        logger.info("=" * 60)

        self._store.cleanup()
        self.feature_groups = {}
        df = df.sort(["symbol", "date"])

        base_cols = ["symbol", "date", "future_return"] + [c for c in REGISTERED_FACTORS if c in df.columns]
        m60_cols = [c for c in df.columns if c.startswith("m60_")]
        base_cols.extend(m60_cols)

        if self.enable_raw_factors:
            self._stream_raw_factors(df)
        if self.enable_m60_stats:
            self._stream_m60_stats(df)
        if self.enable_events:
            self._stream_events(df)
        if self.enable_signals:
            self._stream_signals(df)
        if self.enable_cs_features:
            self._stream_cs_features_chunked(df)
        if self.enable_decay:
            self._stream_decay(df)
        if self.enable_interactions:
            self._stream_interactions(df)
        self._stream_cs_alpha_features_chunked(df)
        if self.enable_derivation:
            self._stream_derivation_features(df)
        self._stream_ecology_features(df)

        total = sum(len(v) for v in self.feature_groups.values())
        logger.info(f"\nStreaming build complete: {total} features in {len(self.feature_groups)} groups")
        for g, cols in self.feature_groups.items():
            logger.info(f"  {g}: {len(cols)} features")

        return self._store

    def _stream_raw_factors(self, df: pl.DataFrame):
        MemoryManager.log_status("raw_factors")
        raw_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        self.feature_groups["raw_factors"] = raw_cols

        group_df = df.select(["symbol", "date"] + raw_cols)
        self._store.save_group("raw_factors", group_df)
        self._store.update_manifest("raw_factors", group_df)
        del group_df
        gc.collect()
        logger.info(f"  raw_factors: {len(raw_cols)} features saved")

    def _stream_m60_stats(self, df: pl.DataFrame):
        MemoryManager.log_status("m60_stats")
        m60_cols = [c for c in df.columns if c.startswith("m60_")]
        self.feature_groups["m60_stats"] = m60_cols

        group_df = df.select(["symbol", "date"] + m60_cols)
        self._store.save_group("m60_stats", group_df)
        self._store.update_manifest("m60_stats", group_df)
        del group_df
        gc.collect()
        logger.info(f"  m60_stats: {len(m60_cols)} features saved")

        # V2: 生成intraday事件和状态特征（从m60因子列衍生）
        self._stream_intraday_features(df)

    def _stream_intraday_features(self, df: pl.DataFrame):
        """V2: 从m60因子列生成intraday事件和状态特征。"""
        MemoryManager.log_status("intraday_features")

        # 检查是否有m60因子列（去掉m60_前缀后的原始因子名）
        m60_factor_cols = [c for c in df.columns if c.startswith("m60_") and c.endswith(("_mean", "_last", "_max", "_std"))]
        if not m60_factor_cols:
            logger.info("  intraday_features: no m60 factor columns, skipping")
            return

        # DailyAggregationEngine需要原始因子列（不带m60_前缀）
        # 但我们已经在日线级别，无法重新运行intraday engine
        # 所以这里直接从m60统计列衍生intraday context特征
        intraday_exprs = []

        for stat_type in ["_mean", "_last", "_max", "_std"]:
            stat_cols = [c for c in m60_factor_cols if c.endswith(stat_type)]
            if stat_cols:
                # 计算各因子在该统计量上的截面排名
                for col in stat_cols:
                    factor_name = col.replace("m60_", "").replace(stat_type, "")
                    intraday_exprs.append(
                        pl.col(col).rank(method="average").over("date").alias(f"ictx_{factor_name}{stat_type}_rank")
                    )

        # 计算m60统计量的衍生特征
        # 趋势强度: last - mean
        mean_cols = {c.replace("m60_", "").replace("_mean", ""): c for c in m60_factor_cols if c.endswith("_mean")}
        last_cols = {c.replace("m60_", "").replace("_last", ""): c for c in m60_factor_cols if c.endswith("_last")}
        common_factors = set(mean_cols.keys()) & set(last_cols.keys())

        for factor_name in common_factors:
            mean_col = mean_cols[factor_name]
            last_col = last_cols[factor_name]
            intraday_exprs.append(
                (pl.col(last_col) - pl.col(mean_col)).alias(f"ictx_{factor_name}_trend_strength")
            )

        # 波动性: std / (mean + eps)
        std_cols = {c.replace("m60_", "").replace("_std", ""): c for c in m60_factor_cols if c.endswith("_std")}
        for factor_name in set(std_cols.keys()) & set(mean_cols.keys()):
            std_col = std_cols[factor_name]
            mean_col = mean_cols[factor_name]
            intraday_exprs.append(
                (pl.col(std_col) / (pl.col(mean_col).abs() + 1e-10)).alias(f"ictx_{factor_name}_cv")
            )

        if not intraday_exprs:
            logger.info("  intraday_features: no derived features, skipping")
            return

        # 应用计算 - 必须包含被引用的m60列
        needed_cols = ["symbol", "date"] + [c for c in df.columns if c.startswith("m60_")]
        df_intraday = df.select(needed_cols).with_columns(intraday_exprs)

        # 只保留ictx_列
        ictx_cols = [c for c in df_intraday.columns if c.startswith("ictx_")]
        df_intraday = df_intraday.select(["symbol", "date"] + ictx_cols)
        self.feature_groups["intraday_context"] = ictx_cols

        self._store.save_group("intraday_context", df_intraday)
        self._store.update_manifest("intraday_context", df_intraday)
        del df_intraday
        gc.collect()
        logger.info(f"  intraday_context: {len(ictx_cols)} features saved")

    def _stream_events(self, df: pl.DataFrame):
        MemoryManager.log_status("events")
        df_ev = self._event_engine.generate(df)
        ev_cols = [c for c in df_ev.columns if c.startswith("ev_")]
        self.feature_groups["events"] = ev_cols

        group_df = df_ev.select(["symbol", "date"] + ev_cols)
        self._store.save_group("events", group_df)
        self._store.update_manifest("events", group_df)
        del df_ev, group_df
        gc.collect()
        logger.info(f"  events: {len(ev_cols)} features saved")

    def _stream_signals(self, df: pl.DataFrame):
        MemoryManager.log_status("signals")
        df_sig = self._signal_features.build(df)
        sig_cols = self._signal_features.get_signal_columns(df_sig)
        self.feature_groups["signals"] = sig_cols

        group_df = df_sig.select(["symbol", "date"] + sig_cols)
        self._store.save_group("signals", group_df)
        self._store.update_manifest("signals", group_df)
        del df_sig, group_df
        gc.collect()
        logger.info(f"  signals: {len(sig_cols)} features saved")

    def _stream_cs_features(self, df: pl.DataFrame):
        MemoryManager.log_status("cross_sectional")
        factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        df_cs = self._cs_features.build(df, factor_cols=factor_cols)
        cs_cols = self._cs_features.get_cs_columns(factor_cols)
        existing_cs = [c for c in cs_cols if c in df_cs.columns]
        self.feature_groups["cross_sectional"] = existing_cs

        group_df = df_cs.select(["symbol", "date"] + existing_cs)
        self._store.save_group("cross_sectional", group_df)
        self._store.update_manifest("cross_sectional", group_df)
        del df_cs, group_df
        gc.collect()
        logger.info(f"  cross_sectional: {len(existing_cs)} features saved")

    def _stream_decay(self, df: pl.DataFrame):
        MemoryManager.log_status("decay")
        factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        exprs = []
        decay_cols = []
        for col in factor_cols:
            for w in self.decay_windows:
                name = f"decay_{col}_{w}"
                exprs.append(pl.col(col).rolling_mean(window_size=w).over("symbol").alias(name))
                decay_cols.append(name)

        if exprs:
            df_decay = df.select(["symbol", "date"] + factor_cols).with_columns(exprs)
            group_df = df_decay.select(["symbol", "date"] + decay_cols)
            self._store.save_group("decay", group_df)
            self._store.update_manifest("decay", group_df)
            del df_decay, group_df
        gc.collect()
        self.feature_groups["decay"] = decay_cols
        logger.info(f"  decay: {len(decay_cols)} features saved")

    def _stream_interactions(self, df: pl.DataFrame):
        MemoryManager.log_status("interactions")
        available = set(df.columns)
        exprs = []
        interaction_cols = []
        needed_cols = set()

        for col_a, col_b in self.interaction_pairs:
            if col_a in available and col_b in available:
                needed_cols.add(col_a)
                needed_cols.add(col_b)
                name_diff = f"inter_{col_a}_{col_b}_diff"
                exprs.append((pl.col(col_a) - pl.col(col_b)).alias(name_diff))
                interaction_cols.append(name_diff)

                name_ratio = f"inter_{col_a}_{col_b}_ratio"
                exprs.append((pl.col(col_a) / (pl.col(col_b) + 1e-10)).alias(name_ratio))
                interaction_cols.append(name_ratio)

        if exprs:
            df_inter = df.select(["symbol", "date"] + list(needed_cols)).with_columns(exprs)
            group_df = df_inter.select(["symbol", "date"] + interaction_cols)
            self._store.save_group("interactions", group_df)
            self._store.update_manifest("interactions", group_df)
            del df_inter, group_df
        gc.collect()
        self.feature_groups["interactions"] = interaction_cols
        logger.info(f"  interactions: {len(interaction_cols)} features saved")

    def _stream_cs_alpha_features(self, df: pl.DataFrame):
        MemoryManager.log_status("cs_alpha")
        df_alpha = self._cs_alpha_features.build(df)
        alpha_cols = self._cs_alpha_features.get_feature_columns(df_alpha)
        if not alpha_cols:
            self.feature_groups["cs_alpha"] = []
            return

        self.feature_groups["cs_alpha"] = alpha_cols
        group_df = df_alpha.select(["symbol", "date"] + alpha_cols)
        self._store.save_group("cs_alpha", group_df)
        self._store.update_manifest("cs_alpha", group_df)
        del df_alpha, group_df
        gc.collect()
        logger.info(f"  cs_alpha: {len(alpha_cols)} features saved")

    def get_all_feature_cols(self) -> List[str]:
        all_cols = []
        for cols in self.feature_groups.values():
            all_cols.extend(cols)
        return all_cols

    def get_feature_groups(self) -> Dict[str, List[str]]:
        return dict(self.feature_groups)

    def get_store(self) -> FeatureStore:
        return self._store

    # ================================================================
    # Chunked streaming: process cross-sectional features by month
    # ================================================================

    def _stream_cs_features_chunked(self, df: pl.DataFrame):
        MemoryManager.log_status("cross_sectional")
        factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]
        cs_cols = self._cs_features.get_cs_columns(factor_cols)
        self.feature_groups["cross_sectional"] = cs_cols

        logger.info(f"  cross_sectional: computing {len(cs_cols)} features by month...")

        df_with_ym = df.select(["symbol", "date"] + factor_cols).with_columns(
            pl.col("date").cast(pl.Utf8).str.slice(0, 7).alias("_ym")
        )
        unique_ym = sorted(df_with_ym["_ym"].unique().to_list())
        logger.info(f"  Processing {len(unique_ym)} months...")

        chunk_dfs = []
        for i, ym in enumerate(unique_ym):
            chunk = df_with_ym.filter(pl.col("_ym") == ym).drop("_ym")
            chunk_cs = self._cs_features.build(chunk, factor_cols=factor_cols)
            existing_cs = [c for c in cs_cols if c in chunk_cs.columns]
            chunk_dfs.append(chunk_cs.select(["symbol", "date"] + existing_cs))
            del chunk, chunk_cs

            if (i + 1) % 12 == 0 or i == len(unique_ym) - 1:
                logger.info(f"    Processed {i + 1}/{len(unique_ym)} months")
                gc.collect()

        del df_with_ym
        gc.collect()

        if chunk_dfs:
            all_cs = pl.concat(chunk_dfs)
            del chunk_dfs
            self._store.save_group("cross_sectional", all_cs)
            self._store.update_manifest("cross_sectional", all_cs)
            del all_cs
        gc.collect()
        logger.info(f"  cross_sectional: {len(cs_cols)} features saved")

    def _stream_cs_alpha_features_chunked(self, df: pl.DataFrame):
        MemoryManager.log_status("cs_alpha")

        needed_cols = ["symbol", "date", "close"] + [c for c in REGISTERED_FACTORS if c in df.columns]
        m60_cols = [c for c in df.columns if c.startswith("m60_")]
        needed_cols.extend(m60_cols)
        needed_cols = [c for c in needed_cols if c in df.columns]

        df_subset = df.select(needed_cols).with_columns(
            pl.col("date").cast(pl.Utf8).str.slice(0, 7).alias("_ym")
        )
        unique_ym = sorted(df_subset["_ym"].unique().to_list())

        logger.info(f"  cs_alpha: computing by month ({len(unique_ym)} months)...")

        chunk_dfs = []
        for i, ym in enumerate(unique_ym):
            chunk = df_subset.filter(pl.col("_ym") == ym).drop("_ym")
            chunk_alpha = self._cs_alpha_features.build(chunk)
            alpha_cols = self._cs_alpha_features.get_feature_columns(chunk_alpha)
            if alpha_cols:
                chunk_dfs.append(chunk_alpha.select(["symbol", "date"] + alpha_cols))
            del chunk, chunk_alpha

            if (i + 1) % 12 == 0 or i == len(unique_ym) - 1:
                logger.info(f"    Processed {i + 1}/{len(unique_ym)} months")
                gc.collect()

        del df_subset
        gc.collect()

        if chunk_dfs:
            all_alpha = pl.concat(chunk_dfs)
            del chunk_dfs
            alpha_cols = self._cs_alpha_features.get_feature_columns(all_alpha)
            self.feature_groups["cs_alpha"] = alpha_cols
            self._store.save_group("cs_alpha", all_alpha)
            self._store.update_manifest("cs_alpha", all_alpha)
            del all_alpha
        else:
            self.feature_groups["cs_alpha"] = []
        gc.collect()
        logger.info(f"  cs_alpha: {len(self.feature_groups.get('cs_alpha', []))} features saved")

    def _stream_ecology_features(self, df: pl.DataFrame):
        """Alpha Ecology特征 - 流式按月计算"""
        MemoryManager.log_status("alpha_ecology")

        needed_cols = ["symbol", "date"] + [c for c in REGISTERED_FACTORS if c in df.columns]
        needed_cols = [c for c in needed_cols if c in df.columns]

        df_subset = df.select(needed_cols).with_columns(
            pl.col("date").cast(pl.Utf8).str.slice(0, 7).alias("_ym")
        )
        unique_ym = sorted(df_subset["_ym"].unique().to_list())

        logger.info(f"  alpha_ecology: computing by month ({len(unique_ym)} months)...")

        chunk_dfs = []
        for i, ym in enumerate(unique_ym):
            chunk = df_subset.filter(pl.col("_ym") == ym).drop("_ym")
            chunk_eco = DiversificationEngine.compute_ecology_features(chunk)
            eco_cols = [c for c in chunk_eco.columns if c.startswith("eco_")]
            if eco_cols:
                chunk_dfs.append(chunk_eco.select(["symbol", "date"] + eco_cols))
            del chunk, chunk_eco

            if (i + 1) % 12 == 0 or i == len(unique_ym) - 1:
                logger.info(f"    Processed {i + 1}/{len(unique_ym)} months")
                gc.collect()

        del df_subset
        gc.collect()

        if chunk_dfs:
            all_eco = pl.concat(chunk_dfs)
            del chunk_dfs
            eco_cols = [c for c in all_eco.columns if c.startswith("eco_")]
            self.feature_groups["alpha_ecology"] = eco_cols
            self._store.save_group("alpha_ecology", all_eco)
            self._store.update_manifest("alpha_ecology", all_eco)
            del all_eco
        else:
            self.feature_groups["alpha_ecology"] = []
        gc.collect()
        logger.info(f"  alpha_ecology: {len(self.feature_groups.get('alpha_ecology', []))} features saved")
