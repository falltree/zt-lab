import gc
import json
import numpy as np
import polars as pl
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple
from core.logger import Logger
from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard

logger = Logger.get_logger("alpha_civilization", "trainhub")


class AlphaCivilizationOS:
    """Alpha文明OS - 统一入口

    完整流程：
    Feature Store → Alpha Embryo → Species Formation → Niche Discovery → Civilization → Meta Evolution → Top20

    不是另起炉灶，而是建立在现有 Feature Store / Label Store / Research Layer 之上
    """

    def __init__(self):
        self._context_engine = None
        self._embryo_lab = None
        self._species_formation = None
        self._niche_discovery = None
        self._civilization_engine = None
        self._meta_evolution = None

    def _get_context_engine(self):
        if self._context_engine is None:
            from engines.ecology.context_engine import ContextEngine
            self._context_engine = ContextEngine()
        return self._context_engine

    def _get_embryo_lab(self):
        if self._embryo_lab is None:
            from trainer.ecology.embryo.embryo_lab import EmbryoLab
            self._embryo_lab = EmbryoLab()
        return self._embryo_lab

    def _get_species_formation(self):
        if self._species_formation is None:
            from trainer.ecology.species_formation import SpeciesFormation
            self._species_formation = SpeciesFormation()
        return self._species_formation

    def _get_niche_discovery(self):
        if self._niche_discovery is None:
            from trainer.ecology.niche_discovery import NicheDiscovery
            self._niche_discovery = NicheDiscovery()
        return self._niche_discovery

    def _get_civilization_engine(self):
        if self._civilization_engine is None:
            from trainer.ecology.civilization.civilization_engine import CivilizationEngine
            self._civilization_engine = CivilizationEngine()
        return self._civilization_engine

    def _get_meta_evolution(self):
        if self._meta_evolution is None:
            from trainer.ecology.civilization.meta_evolution import MetaEvolution
            self._meta_evolution = MetaEvolution()
        return self._meta_evolution

    def build_context(self) -> bool:
        """第一层：构建Civilization Data Layer"""
        logger.info("=" * 60)
        logger.info("Layer 1: Civilization Data Layer")
        logger.info("=" * 60)

        with ExecutionGuard.enter("context_engine"):
            engine = self._get_context_engine()
            engine.build_all()

        logger.info("Context data built successfully")
        return True

    def spawn_embryos(self, n_embryos: int = 5000, universe_symbols: set = None) -> list:
        """第三层：Alpha Embryo Lab"""
        logger.info("=" * 60)
        logger.info("Layer 3: Alpha Embryo Lab")
        logger.info("=" * 60)

        label_df = self._load_labels()
        if label_df is None or label_df.is_empty():
            logger.error("No label data available. Run training first.")
            return []

        if universe_symbols is not None:
            logger.info(f"  Using universe: {len(universe_symbols)} symbols")

        lab = self._get_embryo_lab()
        seeds = lab.run(n_embryos=n_embryos, label_df=label_df, universe_symbols=universe_symbols)

        logger.info(f"Embryo Lab: {len(seeds)} Alpha Seeds generated")
        return seeds

    def form_species(self, seeds: list = None) -> list:
        """第五层：Species Formation"""
        logger.info("=" * 60)
        logger.info("Layer 5: Species Formation")
        logger.info("=" * 60)

        if seeds is None:
            from trainer.ecology.embryo.embryo_lab import EmbryoLab
            seeds = EmbryoLab.load_seeds()

        if not seeds:
            logger.error("No seeds available. Run spawn_embryos first.")
            return []

        formation = self._get_species_formation()
        species_list = formation.form_species(seeds)

        logger.info(f"Species Formation: {len(species_list)} species formed")
        for s in species_list:
            logger.info(f"  {s.species_id}: {s.display_name} ({s.n_members} members, IC={s.avg_fitness:.4f})")

        return species_list

    def discover_niches(self, species_list: list = None) -> Tuple:
        """第六层：Niche Discovery"""
        logger.info("=" * 60)
        logger.info("Layer 6: Niche Discovery")
        logger.info("=" * 60)

        if species_list is None:
            from trainer.ecology.species_formation import SpeciesFormation
            species_list = SpeciesFormation.load_species()

        if not species_list:
            logger.error("No species available. Run form_species first.")
            return [], {}

        species_members = {}
        for s in species_list:
            from trainer.ecology.embryo.embryo_lab import FeatureGenome
            members = [FeatureGenome(genome_id=mid, features=mf) for mid, mf in zip(s.member_ids, s.member_features)]
            species_members[s.species_id] = members

        discovery = self._get_niche_discovery()
        niches, profiles = discovery.discover_niches(species_members)

        logger.info(f"Niche Discovery: {len(niches)} niches discovered")
        return niches, profiles

    def allocate_civilization(self, species_list: list = None, niche_profiles: dict = None,
                              regime: str = "sideways", risk_appetite: str = "neutral",
                              risk_confidence: float = 0.5) -> dict:
        """第七层：Civilization Engine"""
        logger.info("=" * 60)
        logger.info("Layer 7: Civilization Engine")
        logger.info("=" * 60)

        if species_list is None:
            from trainer.ecology.species_formation import SpeciesFormation
            species_list = SpeciesFormation.load_species()

        if not species_list:
            logger.error("No species available.")
            return {}

        if niche_profiles is None:
            from trainer.ecology.niche_discovery import NicheDiscovery
            _, niche_profiles = NicheDiscovery.load_niches()

        engine = self._get_civilization_engine()
        state = engine.allocate(
            species_list, niche_profiles,
            regime=regime, risk_appetite=risk_appetite,
            risk_confidence=risk_confidence,
        )

        logger.info(f"Civilization: {state.active_species}/{state.total_species} active species")
        return state

    def meta_evolve(self, species_list: list = None, niche_profiles: dict = None,
                    n_generations: int = 15) -> dict:
        """第八层：Meta Evolution"""
        logger.info("=" * 60)
        logger.info("Layer 8: Meta Evolution")
        logger.info("=" * 60)

        if species_list is None:
            from trainer.ecology.species_formation import SpeciesFormation
            species_list = SpeciesFormation.load_species()

        if not species_list:
            logger.error("No species available.")
            return {}

        if niche_profiles is None:
            from trainer.ecology.niche_discovery import NicheDiscovery
            _, niche_profiles = NicheDiscovery.load_niches()

        snapshot_history = self._load_snapshot_history()

        meta = self._get_meta_evolution()
        best_genome = meta.evolve(
            species_list, niche_profiles,
            snapshot_history=snapshot_history,
            n_generations=n_generations,
        )

        logger.info(f"Meta Evolution: best fitness={best_genome.fitness:.4f}")
        return best_genome

    def run_full_cycle(self, n_embryos: int = 5000) -> bool:
        """运行完整的Alpha文明进化周期"""
        logger.info("=" * 60)
        logger.info("Alpha Civilization OS - Full Cycle")
        logger.info("=" * 60)

        logger.info("[0/7] Building universe...")
        universe_symbols = self._build_train_universe()
        if not universe_symbols:
            logger.error("Failed to build universe, aborting")
            return False
        logger.info(f"  Train universe: {len(universe_symbols)} symbols")

        try:
            logger.info("[1/7] Building context data...")
            self.build_context()
        except Exception as e:
            logger.warning(f"Context build skipped: {e}")

        logger.info("[2/7] Spawning embryos...")
        seeds = self.spawn_embryos(n_embryos=n_embryos, universe_symbols=universe_symbols)
        if not seeds:
            logger.error("No seeds generated, aborting")
            return False

        logger.info("[3/7] Forming species...")
        species_list = self.form_species(seeds)
        if not species_list:
            logger.error("No species formed, aborting")
            return False

        logger.info("[4/7] Discovering niches...")
        niches, profiles = self.discover_niches(species_list)

        logger.info("[5/7] Allocating civilization...")
        regime = self._detect_current_regime()
        risk_appetite = self._detect_risk_appetite()
        state = self.allocate_civilization(
            species_list, profiles,
            regime=regime, risk_appetite=risk_appetite,
        )

        logger.info("[6/7] Meta evolving...")
        self.meta_evolve(species_list, profiles)

        logger.info("[7/7] Generating Top20...")
        top20 = self.predict_top20()
        if top20 is not None and not top20.is_empty():
            logger.info(f"  Top20 generated successfully")
        else:
            logger.warning("  Top20 generation failed (non-fatal)")

        logger.info("=" * 60)
        logger.info("Alpha Civilization OS - Full Cycle Complete")
        logger.info("=" * 60)
        return True

    def predict_top20(self, date_str: str = None, n: int = 20) -> Optional[pl.DataFrame]:
        """第九层：Production - 生成Top20"""
        from trainer.ecology.species_formation import SpeciesFormation
        from trainer.ecology.civilization.civilization_engine import CivilizationEngine

        species_list = SpeciesFormation.load_species()
        if not species_list:
            logger.error("No species available. Run full cycle first.")
            return None

        state = CivilizationEngine.load_latest_state()
        if state is None:
            logger.error("No civilization state. Run full cycle first.")
            return None

        feature_df = self._load_latest_features(date_str)
        if feature_df is None or feature_df.is_empty():
            logger.error("No feature data available")
            return None

        target_date = self._resolve_target_date(date_str, feature_df)
        universe_symbols = self._build_production_universe(target_date)
        if not universe_symbols:
            logger.warning("Production universe is empty, using all symbols")
        else:
            logger.info(f"  Production universe: {len(universe_symbols)} symbols for {target_date}")

        if universe_symbols:
            before = feature_df.height
            feature_df = feature_df.filter(pl.col("symbol").is_in(universe_symbols))
            logger.info(f"  Feature data universe filter: {before} → {feature_df.height} rows")

        if feature_df.is_empty():
            logger.error("No feature data available after universe filtering")
            return None

        engine = CivilizationEngine()
        top_species, ic_report = self._select_top_species_by_ic(
            species_list, feature_df, target_date, top_k=max(3, len(species_list) // 3)
        )
        if ic_report:
            logger.info(f"  Species IC selection for {target_date}:")
            for sid, ic_val in ic_report[:5]:
                sp_name = next((s.display_name for s in species_list if s.species_id == sid), sid)
                logger.info(f"    {sid} ({sp_name}): IC={ic_val:.4f}")

        if not top_species:
            logger.warning("  No species with positive IC, using all species")
            top_species = species_list

        top_allocations = {
            sp.species_id: state.species_allocations.get(sp.species_id, 0.0)
            for sp in top_species
        }

        top20 = engine.compute_top20(
            top_species, top_allocations, feature_df,
            n=n,
        )

        if top20 is not None and not top20.is_empty():
            top20 = self._enrich_top20(top20, target_date)
            self._save_top20(top20, target_date)
            self._save_top20_history(top20, target_date)

        return top20

    def _load_labels(self) -> Optional[pl.DataFrame]:
        label_path = PathGuard.get_project_root() / "storage" / "cache" / "features" / "labels" / "data.parquet"
        if not label_path.exists():
            logger.warning(f"Label data not found at {label_path}")
            return None
        return PathGuard.read_parquet(label_path)

    def _load_snapshot_history(self) -> Optional[pl.DataFrame]:
        snap_path = PathGuard.get_project_root() / "storage" / "market" / "market_snapshot_history.parquet"
        if not snap_path.exists():
            return None
        return PathGuard.read_parquet(snap_path)

    def _load_latest_features(self, date_str: str = None, universe_symbols: set = None) -> Optional[pl.DataFrame]:
        from trainer.features.feature_store import FeatureStore
        store = FeatureStore()

        species_features = self._collect_species_features()
        if not species_features:
            manifest = store.get_manifest()
            if manifest is None:
                return None
            species_features = set(manifest["feature"].to_list())

        needed = sorted(species_features)
        if not needed:
            return None

        feature_df = store.load_features(needed, filter_symbols=universe_symbols)
        return feature_df

    def _collect_species_features(self) -> set:
        try:
            sp_file = sorted((PathGuard.get_project_root() / "storage" / "evolution" / "species").glob("*.json"))[-1]
            with open(sp_file) as f:
                data = json.load(f)
            feats = set()
            for sp in data.get("species", []):
                for mf in sp.get("member_features", []):
                    feats.update(mf)
                feats.update(sp.get("core_features", []))
            return feats
        except Exception:
            return set()

    def _select_top_species_by_ic(
        self, species_list, feature_df: pl.DataFrame, target_date: date, top_k: int = 5
    ) -> tuple:
        from scipy.stats import spearmanr

        dates = sorted(feature_df["date"].unique().to_list())
        cutoff = target_date - timedelta(days=60)
        recent = feature_df.filter(
            (pl.col("date") >= cutoff) & (pl.col("date") <= target_date)
        )
        if recent.height < 100:
            return species_list, []

        label_path = PathGuard.get_project_root() / "storage" / "cache" / "features" / "labels" / "data.parquet"
        if not label_path.exists():
            return species_list, []
        labels = pl.read_parquet(str(label_path))
        label_col = None
        for c in ["future_return_5d", "future_return_1d"]:
            if c in labels.columns:
                label_col = c
                break
        if label_col is None:
            return species_list, []

        recent_labels = labels.filter(
            (pl.col("date") >= cutoff) & (pl.col("date") <= target_date)
        ).select(["symbol", "date", label_col])

        ic_results = []
        for species in species_list:
            all_feats = set()
            for mf in species.member_features:
                all_feats.update(mf)
            all_feats.update(species.core_features)

            available = [f for f in all_feats if f in recent.columns]
            if not available:
                continue

            species_data = recent.select(["symbol", "date"] + available)
            merged = species_data.join(recent_labels, on=["symbol", "date"], how="inner")
            if merged.height < 50:
                continue

            ics = []
            for d in merged["date"].unique().to_list():
                day = merged.filter(pl.col("date") == d)
                if day.height < 20:
                    continue
                feat_vals = day.select(available).fill_null(0).to_numpy().mean(axis=1)
                label_vals = day[label_col].fill_null(0).to_numpy()
                if feat_vals.std() < 1e-10 or label_vals.std() < 1e-10:
                    continue
                corr, _ = spearmanr(feat_vals, label_vals)
                if not np.isnan(corr):
                    ics.append(corr)

            if ics:
                mean_ic = np.mean(ics)
                ic_results.append((species, mean_ic))

        if not ic_results:
            return species_list, []

        ic_results.sort(key=lambda x: -x[1])
        positive_ic = [(sp, ic) for sp, ic in ic_results if ic > 0]
        selected = [sp for sp, _ in positive_ic[:top_k]]
        report = [(sp.species_id, ic) for sp, ic in ic_results[:top_k]]

        return selected, report

    def _detect_current_regime(self) -> str:
        try:
            from trainer.ecology.stress.regime_map import RegimeMap
            regime_map = RegimeMap.load()
            if regime_map:
                latest_date = max(regime_map.keys())
                return regime_map[latest_date]
        except Exception:
            pass
        return "sideways"

    def _detect_risk_appetite(self) -> str:
        try:
            snap_path = PathGuard.get_project_root() / "storage" / "market" / "market_snapshot_history.parquet"
            if snap_path.exists():
                df = pl.scan_parquet(str(snap_path)).sort("date", descending=True).head(1).collect(streaming=True)
                if not df.is_empty() and "risk_appetite" in df.columns:
                    return df["risk_appetite"][0]
        except Exception:
            pass
        return "neutral"

    def _build_train_universe(self) -> set:
        """构建训练用universe - 从FeatureStore的label数据中获取所有日期的universe"""
        from engines.universe.universe_engine import UniverseEngine

        meta = UniverseEngine.get_metadata()
        if meta is None or meta.is_empty():
            meta = UniverseEngine.build_symbol_metadata(force=True)

        if meta is None or meta.is_empty():
            logger.error("Cannot build symbol metadata")
            return set()

        cfg = {
            "exclude_st": True,
            "exclude_bj": True,
            "exclude_delisting": True,
            "min_list_days_train": 120,
        }

        excluded = set()
        if cfg["exclude_bj"]:
            excluded |= set(meta.filter(pl.col("is_bj"))["symbol"].to_list())
        if cfg["exclude_st"]:
            excluded |= set(meta.filter(pl.col("is_st"))["symbol"].to_list())
        if cfg["exclude_delisting"]:
            excluded |= set(meta.filter(pl.col("name").str.contains("退"))["symbol"].to_list())

        label_df = self._load_labels()
        if label_df is not None and not label_df.is_empty():
            latest_date = label_df["date"].max()
            min_calendar_days = int(cfg["min_list_days_train"] * 1.5)
            min_list_date = latest_date - timedelta(days=min_calendar_days)
            new_stocks = meta.filter(
                pl.col("list_date").is_not_null() & (pl.col("list_date") > min_list_date)
            )["symbol"].to_list()
            excluded |= set(new_stocks)

        all_symbols = set(meta["symbol"].to_list()) - excluded
        logger.info(f"  Train universe: {len(all_symbols)} symbols (excluded {len(excluded)})")
        return all_symbols

    def _build_production_universe(self, target_date: date) -> set:
        """构建生产用universe - 使用UniverseEngine.build_production_universe()"""
        from engines.universe.universe_engine import UniverseEngine

        universe = UniverseEngine.build_production_universe(target_date=target_date)
        return universe

    def _resolve_target_date(self, date_str: str, feature_df: pl.DataFrame) -> date:
        """解析目标日期"""
        if date_str:
            try:
                if len(date_str) == 8 and date_str.isdigit():
                    return date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
                return date.fromisoformat(date_str)
            except (ValueError, IndexError):
                pass

        dates = sorted(feature_df["date"].unique().to_list())
        return dates[-1]

    def _enrich_top20(self, top20: pl.DataFrame, target_date: date):
        """为Top20添加名称、概念、收盘价、连续上榜天数等元数据"""
        symbols = top20["symbol"].to_list()

        name_map = self._get_name_map()
        if name_map:
            names = [name_map.get(s, "") for s in symbols]
            top20.insert_column(1, pl.Series("name", names))

        advantage_concepts = self._get_advantage_concepts(symbols, target_date)
        if advantage_concepts:
            concepts = [advantage_concepts.get(s, "") for s in symbols]
            top20 = top20.with_columns(pl.Series("concepts", concepts))

        pick_prices = self._get_pick_prices(symbols, target_date)
        latest_prices = self._get_latest_prices(symbols)

        pick_list = [pick_prices.get(s, None) for s in symbols]
        latest_list = [latest_prices.get(s, None) for s in symbols]
        change_list = []
        for s in symbols:
            p = pick_prices.get(s)
            l = latest_prices.get(s)
            if p and l and p > 0:
                change_list.append(round((l - p) / p * 100, 2))
            else:
                change_list.append(None)

        top20 = top20.with_columns([
            pl.Series("pick_close", pick_list, dtype=pl.Float64),
            pl.Series("latest_close", latest_list, dtype=pl.Float64),
            pl.Series("change_pct", change_list, dtype=pl.Float64),
        ])

        streak_map = self._compute_streaks(target_date, symbols)
        streak_list = [streak_map.get(s, 0) + 1 for s in symbols]
        top20 = top20.with_columns(pl.Series("streak", streak_list, dtype=pl.Int32))

        return top20

    def _get_name_map(self) -> dict:
        try:
            from engines.universe.universe_engine import UniverseEngine
            return UniverseEngine.get_name_map() or {}
        except Exception:
            return {}

    def _get_advantage_concepts(self, symbols: list, target_date: date) -> dict:
        """获取每只股票的优势概念：股票所属概念与当日优势概念的交集，最多2个。

        逻辑：这只股票被选中，是因为它所属的XX概念当前有市场优势。
        优势概念 = 当日top3热点概念 + 所有cluster对应的概念（按cluster动量排序）。
        对于没有匹配到优势概念的股票，取其所属概念中动量最高的cluster对应的概念。
        """
        try:
            concept_path = PathGuard.get_project_root() / "storage" / "meta" / "concept_map.parquet"
            if not concept_path.exists():
                return {}
            df = PathGuard.read_parquet(concept_path)
            if df.is_empty():
                return {}

            hot_concepts = self._get_hot_concepts(target_date)
            cluster_ranking = self._get_cluster_ranking(target_date)
            concept_cluster_map = self._build_concept_cluster_map()

            subset = df.filter(pl.col("symbol").is_in(symbols))
            stock_concepts = {}
            for row in subset.iter_rows(named=True):
                sym = row["symbol"]
                name = row.get("sector_name", "")
                if sym not in stock_concepts:
                    stock_concepts[sym] = []
                stock_concepts[sym].append(name)

            result = {}
            for sym in symbols:
                own = stock_concepts.get(sym, [])
                if not own:
                    result[sym] = ""
                    continue

                if hot_concepts:
                    matched = [c for c in own if c in hot_concepts]
                    if matched:
                        result[sym] = ",".join(matched[:2])
                        continue

                if cluster_ranking and concept_cluster_map:
                    best = None
                    best_rank = len(cluster_ranking) + 1
                    for c in own:
                        cluster = concept_cluster_map.get(c)
                        if cluster and cluster in cluster_ranking:
                            rank = cluster_ranking[cluster]
                            if rank < best_rank:
                                best_rank = rank
                                best = c
                    if best:
                        result[sym] = best
                    else:
                        result[sym] = ""
                else:
                    result[sym] = ""
            return result
        except Exception:
            return {}

    def _get_cluster_ranking(self, target_date: date) -> dict:
        """获取当日cluster动量排名 {cluster_name: rank}，rank越小动量越高"""
        try:
            cr_path = PathGuard.get_project_root() / "storage" / "market" / "concept_rotation.parquet"
            if not cr_path.exists():
                return {}
            df = PathGuard.read_parquet(cr_path)
            day = df.filter(pl.col("date") == target_date)
            if day.is_empty():
                before = df.filter(pl.col("date") < target_date).sort("date")
                if before.is_empty():
                    return {}
                day = before.tail(1)
            if day.is_empty():
                return {}
            row = day.row(0, named=True)
            cluster_momentum = {}
            for k, v in row.items():
                if k.endswith("_CLUSTER") and v is not None:
                    try:
                        cluster_momentum[k] = float(v)
                    except (TypeError, ValueError):
                        pass
            sorted_clusters = sorted(cluster_momentum.items(), key=lambda x: -x[1])
            return {name: rank for rank, (name, _) in enumerate(sorted_clusters)}
        except Exception:
            return {}

    def _build_concept_cluster_map(self) -> dict:
        """构建 concept_name -> cluster_name 的映射"""
        try:
            from engines.ecology.index_classifier import get_sector_clusters
            clusters = get_sector_clusters()
            concept_path = PathGuard.get_project_root() / "storage" / "meta" / "concept_map.parquet"
            if not concept_path.exists():
                return {}
            cm = pl.read_parquet(str(concept_path))

            code_to_cluster = {}
            for cluster_name, cluster_def in clusters.items():
                codes = cluster_def.get("codes", set()) if isinstance(cluster_def, dict) else cluster_def
                for code in codes:
                    if code.startswith("880"):
                        code_to_cluster[code] = cluster_name

            result = {}
            for row in cm.filter(pl.col("sector_code").is_in(list(code_to_cluster.keys()))).iter_rows(named=True):
                cluster = code_to_cluster.get(row["sector_code"])
                if cluster:
                    result[row["sector_name"]] = cluster
            return result
        except Exception:
            return {}

    def _get_hot_concepts(self, target_date: date) -> list:
        """获取指定日期的市场优势概念名称列表。

        范围：top3热点概念 + 动量>0的cluster对应的880概念指数名称。
        如果当日无数据，向前查找最近有数据的日期。
        """
        try:
            cr_path = PathGuard.get_project_root() / "storage" / "market" / "concept_rotation.parquet"
            if not cr_path.exists():
                return []
            df = PathGuard.read_parquet(cr_path)

            day = df.filter(pl.col("date") == target_date)
            if day.is_empty():
                before = df.filter(pl.col("date") < target_date).sort("date")
                if before.is_empty():
                    return []
                day = before.tail(1)

            if day.is_empty():
                return []
            row = day.row(0, named=True)

            concepts = []
            for i in range(1, 4):
                name = row.get(f"top{i}_name", "")
                if name:
                    concepts.append(name)

            cluster_momentum = {}
            for k, v in row.items():
                if k.endswith("_CLUSTER") and v is not None:
                    cluster_name = k.replace("_CLUSTER", "")
                    try:
                        cluster_momentum[cluster_name] = float(v)
                    except (TypeError, ValueError):
                        pass

            for cluster_name, momentum in sorted(cluster_momentum.items(), key=lambda x: -x[1]):
                if momentum <= 0:
                    break
                cluster_concepts = self._get_cluster_concept_names(cluster_name + "_CLUSTER")
                for c in cluster_concepts:
                    if c not in concepts:
                        concepts.append(c)

            return concepts
        except Exception:
            return []

    def _get_cluster_concept_names(self, cluster_name: str) -> list:
        """根据cluster名称获取其对应的880概念指数名称列表"""
        try:
            from engines.ecology.index_classifier import get_sector_clusters
            clusters = get_sector_clusters()
            if cluster_name not in clusters:
                return []
            cluster_def = clusters[cluster_name]
            codes = cluster_def.get("codes", set()) if isinstance(cluster_def, dict) else cluster_def
            concept_codes = [c for c in codes if c.startswith("880")]

            if not concept_codes:
                return []

            concept_path = PathGuard.get_project_root() / "storage" / "meta" / "concept_map.parquet"
            if not concept_path.exists():
                return []
            df = PathGuard.read_parquet(concept_path)
            names = df.filter(
                pl.col("sector_code").is_in(concept_codes)
            )["sector_name"].unique().to_list()
            return names
        except Exception:
            return []

    def _get_pick_prices(self, symbols: list, target_date: date) -> dict:
        try:
            raw_path = PathGuard.get_raw_path("daily")
            year_dir = raw_path / f"year={target_date.year}" / f"month={target_date.month:02d}"
            if not year_dir.exists():
                return {}
            df = PathGuard.read_parquet(str(year_dir / "data.parquet"))
            day_data = df.filter(
                (pl.col("date") == target_date) & (pl.col("symbol").is_in(symbols))
            )
            if day_data.is_empty():
                return {}
            return {row["symbol"]: float(row["close"]) for row in day_data.iter_rows(named=True)}
        except Exception:
            return {}

    def _get_latest_prices(self, symbols: list) -> dict:
        try:
            raw_path = PathGuard.get_raw_path("daily")
            year_dirs = sorted([d for d in raw_path.iterdir() if d.is_dir() and d.name.startswith("year=")])
            if not year_dirs:
                return {}
            latest_year = year_dirs[-1]
            month_dirs = sorted([d for d in latest_year.iterdir() if d.is_dir() and d.name.startswith("month=")])
            if not month_dirs:
                return {}
            latest_month = month_dirs[-1]
            df = PathGuard.read_parquet(str(latest_month / "data.parquet"))
            dates = sorted(df["date"].unique().to_list())
            if not dates:
                return {}
            latest_date = dates[-1]
            day_data = df.filter(
                (pl.col("date") == latest_date) & (pl.col("symbol").is_in(symbols))
            )
            if day_data.is_empty():
                return {}
            return {row["symbol"]: float(row["close"]) for row in day_data.iter_rows(named=True)}
        except Exception:
            return {}

    def _compute_streaks(self, target_date: date, symbols: list) -> dict:
        try:
            history_path = PathGuard.get_project_root() / "storage" / "evolution" / "top20_history.parquet"
            if not history_path.exists():
                return {}
            df = PathGuard.read_parquet(history_path)
            if df.is_empty():
                return {}

            recent = df.filter(pl.col("date") <= target_date).sort("date", descending=True).head(60)
            if recent.is_empty():
                return {}

            streak_map = {}
            for sym in symbols:
                streak = 0
                for row in recent.iter_rows(named=True):
                    top20_syms = row.get("top20_symbols", "")
                    if sym in top20_syms.split(","):
                        streak += 1
                    else:
                        break
                streak_map[sym] = streak
            return streak_map
        except Exception:
            return {}

    def _save_top20_history(self, top20: pl.DataFrame, target_date: date):
        try:
            history_path = PathGuard.get_project_root() / "storage" / "evolution" / "top20_history.parquet"
            PathGuard.ensure_dir(history_path.parent)

            top20_syms = ",".join(top20["symbol"].to_list()[:20])
            top50_syms = ",".join(top20["symbol"].to_list()[:50])

            new_row = pl.DataFrame({
                "date": [target_date],
                "top20_symbols": [top20_syms],
                "top50_symbols": [top50_syms],
            })

            if history_path.exists():
                existing = PathGuard.read_parquet(history_path)
                existing = existing.filter(pl.col("date") != target_date)
                updated = pl.concat([existing, new_row]).sort("date")
                PathGuard.write_parquet(updated, history_path)
            else:
                PathGuard.write_parquet(new_row, history_path)
        except Exception as e:
            logger.warning(f"Failed to save top20 history: {e}")

    def _save_top20(self, top20: pl.DataFrame, target_date: date):
        """保存Top20到predictions目录"""
        import json
        pred_dir = PathGuard.get_predictions_path()
        PathGuard.ensure_dir(pred_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = pred_dir / f"top20_{target_date.strftime('%Y%m%d')}_{timestamp}.parquet"
        PathGuard.write_parquet(top20, out_path)
        logger.info(f"  Top20 saved to {out_path}")

        latest_path = pred_dir / "top20_latest.parquet"
        PathGuard.write_parquet(top20, latest_path)

        date_path = pred_dir / f"top20_{target_date.strftime('%Y%m%d')}.parquet"
        PathGuard.write_parquet(top20, date_path)
