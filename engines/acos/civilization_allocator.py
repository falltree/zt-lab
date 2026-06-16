"""Civilization Allocator - ACOS统一文明调度器。

唯一Top20生成器。以后全系统只允许一个Civilization Top20。

流程:
    MarketSnapshot
        ↓
    Civilization Allocation (Core/Hunter预算)
        ↓
    Species Alpha (每个物种输出alpha_score，不输出Top20)
        ↓
    Portfolio Construction (CivilizationWeight × SpeciesWeight × SpeciesAlpha)
        ↓
    Theme Overlay (主题强化)
        ↓
    Size Overlay (市值惩罚/奖励)
        ↓
    Quality Overlay (基本面加分)
        ↓
    唯一Top20

禁止:
- species top20
- hunter top20
- core top20
- regime top20

保留:
- civilization top20 (唯一)
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from core.logger import Logger
from engines.acos.market_snapshot import MarketSnapshot, MarketSnapshotEngine

logger = Logger.get_logger("civilization_allocator", "trainhub")


@dataclass
class CivilizationTop20:
    snapshot: MarketSnapshot
    data: List[Dict] = field(default_factory=list)
    species_alpha_detail: Dict[str, Dict] = field(default_factory=dict)
    theme_exposure: Dict[str, float] = field(default_factory=dict)
    size_exposure: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "snapshot": self.snapshot.to_dict(),
            "data": self.data,
            "theme_exposure": self.theme_exposure,
            "size_exposure": self.size_exposure,
        }


class CivilizationAllocator:
    """ACOS统一文明调度器 — 唯一Top20生成器。"""

    SIZE_MULTIPLIER = {
        "micro_cap": 1.25,
        "small_cap": 1.15,
        "mid_cap": 1.0,
        "large_cap": 0.8,
        "mega_cap": 0.6,
    }

    THEME_BONUS = 0.20
    SIZE_BONUS_WEIGHT = 0.08
    QUALITY_BONUS_WEIGHT = 0.10
    DIVERSIFY_MAX_SAME_INDUSTRY = 3
    DIVERSIFY_MAX_SAME_THEME = 4

    SIZE_ADJUSTMENT = {
        "micro_cap": 0.02,
        "small_cap": 0.01,
        "mid_cap": 0.0,
        "large_cap": -0.01,
        "mega_cap": -0.02,
    }

    ECOLOGY_POOL_DEFS = {
        "trend_follower": "trend",
        "mean_reverter": "revert",
        "defensive": "quality",
        "volatility_harvester": "volatility",
        "momentum_rider": "trend",
        "crisis_survivor": "quality",
        "smallcap_hunter": "smallcap",
        "momentum_breakout": "trend",
        "liquidity_raider": "volatility",
        "sentiment_chaser": "revert",
        "volatility_predator": "volatility",
    }

    COARSE_TOP_N = 200  # 第一阶段粗筛数量

    @classmethod
    def build_top20(cls, date_str: str,
                    cs_df: pl.DataFrame = None,
                    n: int = 20) -> CivilizationTop20:
        """构建唯一Civilization Top20。

        两阶段选股:
            Stage 1 (粗筛): IC加权评分 → Top200
            Stage 2 (精筛): 临界事件+量价+动量+共识度 → Top20

        完整链路:
            Universe → Ecology Pools → Species Alpha (normalized) →
            Civilization Merge → Theme Overlay → Size Overlay →
            Quality Overlay → [Stage1: Top200] →
            Critical Event Overlay → Volume-Price → Momentum → Consensus →
            [Stage2: Top20] → Diversification → 唯一Top20
        """
        if cs_df is None:
            cs_df = cls._load_cs(date_str)
        if cs_df is None or cs_df.is_empty():
            logger.error(f"无CS数据: {date_str}")
            return CivilizationTop20(snapshot=MarketSnapshot(date=date_str))

        snapshot = MarketSnapshotEngine.build(date_str, cs_df)

        universe = cls._build_universe(date_str, cs_df)
        if universe:
            cs_df = cs_df.filter(pl.col("symbol").is_in(universe))

        pools = cls._build_ecology_pools(cs_df)

        species_alphas, ic_cache = cls._compute_species_alphas(cs_df, snapshot, pools)

        final_alpha = cls._construct_portfolio(species_alphas, cs_df, snapshot, ic_cache)

        final_alpha = cls._apply_theme_overlay(final_alpha, snapshot)

        final_alpha = cls._apply_size_overlay(final_alpha)

        final_alpha = cls._apply_quality_overlay(final_alpha)

        # === Stage 1: 粗筛 Top200 ===
        coarse_n = min(cls.COARSE_TOP_N, final_alpha.height)
        coarse_top = final_alpha.sort("final_alpha", descending=True).head(coarse_n)
        logger.info(f"  Stage1 粗筛: {coarse_n} candidates from {final_alpha.height} stocks")

        # === Stage 2: 精筛 Top20 ===
        refined = cls._fine_screen(coarse_top, cs_df, species_alphas, date_str, snapshot, n)

        top20 = cls._apply_diversification(refined, n, species_alphas, snapshot)

        cls._save_top20_history(date_str, final_alpha, n)

        top20 = cls._enrich_metadata(top20, date_str)

        theme_exp = cls._compute_theme_exposure(top20)
        size_exp = cls._compute_size_exposure(top20)

        result = CivilizationTop20(
            snapshot=snapshot,
            data=top20,
            species_alpha_detail=cls._extract_species_detail(species_alphas, top20),
            theme_exposure=theme_exp,
            size_exposure=size_exp,
        )

        pool_stats = {k: len(v) for k, v in pools.items()}
        logger.info(f"Civilization Top20 [{date_str}]: regime={snapshot.market_regime} "
                     f"risk={snapshot.risk_appetite} style={snapshot.style} "
                     f"theme={snapshot.lead_theme} core={snapshot.civilization_allocation.get('core_weight', 0):.0%} "
                     f"hunter={snapshot.civilization_allocation.get('hunter_weight', 0):.0%} "
                     f"pools={pool_stats}")

        return result

    @classmethod
    def _load_cs(cls, date_str: str) -> Optional[pl.DataFrame]:
        """加载CS截面数据并合并Meta因子。"""
        try:
            from core.path_guard import PathGuard
            from datetime import date as date_type
            y, m, d = date_str.split("-")
            target_date = date_type(int(y), int(m), int(d))
            cs_path = PathGuard.get_cs_path("daily", year=int(y), month=int(m))
            parquet_file = cs_path / "data.parquet"
            if parquet_file.exists():
                month_cs = PathGuard.read_parquet(str(parquet_file))
                drop_cols = [c for c in ["year", "month"] if c in month_cs.columns]
                if drop_cols:
                    month_cs = month_cs.drop(drop_cols)
                day_cs = month_cs.filter(pl.col("date") == target_date)

                day_cs = cls._merge_meta_factors(day_cs, date_str)

                return day_cs
        except Exception as e:
            logger.error(f"加载CS数据失败: {e}")
        return None

    @classmethod
    def _merge_meta_factors(cls, cs_df: pl.DataFrame, date_str: str) -> pl.DataFrame:
        """将Meta因子合并到CS数据中，让物种进化时可以访问。"""
        try:
            from core.path_guard import PathGuard
            meta_path = PathGuard.get_project_root() / "storage" / "factors" / "meta_daily" / "data.parquet"
            if not meta_path.exists():
                return cs_df

            meta_df = PathGuard.read_parquet(str(meta_path))
            from datetime import date as date_type
            y, m, d = date_str.split("-")
            target_date = date_type(int(y), int(m), int(d))
            day_meta = meta_df.filter(pl.col("date") == target_date)

            if day_meta.is_empty():
                return cs_df

            meta_cols = [c for c in day_meta.columns if c not in ("symbol", "date")]
            day_meta = day_meta.select(["symbol"] + meta_cols)
            cs_df = cs_df.join(day_meta, on="symbol", how="left")
            for c in meta_cols:
                if c in cs_df.columns:
                    cs_df = cs_df.with_columns(pl.col(c).fill_null(0.5))
        except Exception:
            pass

        return cs_df

    @classmethod
    def _build_universe(cls, date_str: str, cs_df: pl.DataFrame) -> Optional[set]:
        try:
            from datetime import date as date_type
            from engines.universe.universe_engine import UniverseEngine
            y, m, d = date_str.split("-")
            target_date = date_type(int(y), int(m), int(d))
            universe = UniverseEngine.build_production_universe(target_date, cs_df)
            return set(universe) if universe else None
        except Exception:
            return None

    @classmethod
    def _build_ecology_pools(cls, cs_df: pl.DataFrame) -> Dict[str, set]:
        """构建生态位Pool — 每个物种在自己的Pool中有优先权。

        Pool定义:
        - trend: ADX>25 + MACD>0 (趋势确立)
        - revert: RSI<30 或 CCI<-100 (超跌/超买反转)
        - smallcap: 流通市值后30%
        - volatility: band_width > 60th percentile (高波动)
        - quality: ROE>15 + 利润同比>20 (高质量)
        - theme: 主题热度 > 0.5
        """
        pools = {
            "trend": set(),
            "revert": set(),
            "smallcap": set(),
            "volatility": set(),
            "quality": set(),
            "theme": set(),
        }

        all_symbols = set(cs_df["symbol"].to_list())

        if "adx" in cs_df.columns and "macd" in cs_df.columns:
            trend_df = cs_df.filter(
                (pl.col("adx") > 25) & (pl.col("macd") > 0)
            )
            pools["trend"] = set(trend_df["symbol"].to_list())

        if "rsi1" in cs_df.columns and "cci" in cs_df.columns:
            revert_df = cs_df.filter(
                (pl.col("rsi1") < 30) | (pl.col("cci") < -100)
            )
            pools["revert"] = set(revert_df["symbol"].to_list())

        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is not None and "float_market_cap" in meta.columns:
                valid_meta = meta.filter(pl.col("float_market_cap") > 0).sort("float_market_cap")
                n_stocks = valid_meta.height
                cutoff = max(1, int(n_stocks * 0.30))
                small_syms = set(valid_meta.head(cutoff)["symbol"].to_list())
                pools["smallcap"] = small_syms & all_symbols

                if "roe" in meta.columns and "profit_yoy" in meta.columns:
                    quality_df = meta.filter(
                        (pl.col("roe") > 15) & (pl.col("profit_yoy") > 20)
                    )
                    pools["quality"] = set(quality_df["symbol"].to_list()) & all_symbols
        except Exception:
            pass

        if "band_width" in cs_df.columns:
            bw_threshold = cs_df["band_width"].quantile(0.60)
            if bw_threshold is not None:
                vol_df = cs_df.filter(pl.col("band_width") > bw_threshold)
                pools["volatility"] = set(vol_df["symbol"].to_list())

        try:
            from engines.ecology.theme_engine import ThemeEngine
            theme_map = ThemeEngine.load_theme_exposure()
            if theme_map is not None:
                theme_cols = [c for c in theme_map.columns if c.startswith("theme_")]
                if theme_cols:
                    max_theme = pl.max_horizontal([pl.col(c) for c in theme_cols])
                    theme_hot = theme_map.with_columns(max_theme.alias("max_theme"))
                    hot_syms = set(
                        theme_hot.filter(pl.col("max_theme") > 0.5)["symbol"].to_list()
                    )
                    pools["theme"] = hot_syms & all_symbols
        except Exception:
            pass

        return pools

    IC_CORRECTION_WINDOW = 20

    @classmethod
    def _compute_species_alphas(cls, cs_df: pl.DataFrame,
                                snapshot: MarketSnapshot,
                                pools: Dict[str, set]) -> Dict[str, pl.DataFrame]:
        """每个物种在全Universe上输出Alpha Score，但在自己的Pool中加权提升。

        软隔离策略:
        - 物种在所有股票上计算alpha
        - 在自己的Pool中的股票，alpha乘以pool_boost(1.5x)
        - 不在Pool中的股票，alpha保持原值
        - 然后做rank_pct归一化到[0,1]

        IC方向校正:
        - 加载近N天CS数据，计算alpha_score与excess_return_1d的截面IC
        - 如果IC<0，反转alpha_score（1-rank_pct）
        - 防止进化出的权重方向与实际收益相反
        """
        from trainer.ecology.species.species_archive import SpeciesArchive
        from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
        from trainer.ecology.species.species_config import SPECIES_REGISTRY
        from core.path_guard import PathGuard
        from engines.acos.alpha_validity import AlphaValidityEngine

        POOL_BOOST = 1.5

        champions = SpeciesArchive.load_all_champions()
        if not champions:
            return {}, {}

        validity_results = cls._get_validity_results(cs_df)
        invalid_species = {sid for sid, r in validity_results.items() if not r.is_valid}
        if invalid_species:
            logger.info(f"  Alpha验证未通过物种(禁止进入文明): {invalid_species}")

        ic_cache = cls._precompute_ic_direction(cs_df)

        species_alphas = {}
        for species_id, genome in champions.items():
            species_cfg = SPECIES_REGISTRY.get(species_id)
            if species_id not in snapshot.species_weights:
                continue

            if species_id in invalid_species:
                logger.debug(f"  跳过FAIL物种: {species_id}")
                continue

            pool_name = cls.ECOLOGY_POOL_DEFS.get(species_id, "trend")
            pool_syms = pools.get(pool_name, set())

            factor_weights = PortfolioReplay._build_factor_weights(
                genome, cs_df.columns,
                allowed_groups=species_cfg.allowed_factor_groups if species_cfg else None
            )
            if not factor_weights:
                continue

            scored = PortfolioReplay._apply_alpha_score(
                cs_df, factor_weights, genome.cs_genome.rank_method
            )

            vol_col = "vol" if "vol" in scored.columns else None
            if vol_col:
                scored = PortfolioReplay._filter_liquidity(scored, vol_col)

            if scored.height < 5:
                continue

            alpha_col = f"alpha_{species_id}"
            scored = scored.select(["symbol", "alpha_score"])

            if pool_syms:
                scored = scored.with_columns(
                    pl.when(pl.col("symbol").is_in(pool_syms))
                    .then(pl.col("alpha_score") * POOL_BOOST)
                    .otherwise(pl.col("alpha_score"))
                    .alias("alpha_score")
                )

            scored = scored.with_columns(
                (pl.col("alpha_score").rank(method="average") / pl.lit(scored.height).cast(pl.Float64)).alias(alpha_col)
            )

            ic_direction = ic_cache.get(species_id, 1.0)
            if ic_direction < 0 and not np.isnan(ic_direction):
                scored = scored.with_columns(
                    (1.0 - pl.col(alpha_col)).alias(alpha_col)
                )
                logger.info(f"  IC校正: {species_id} IC={ic_direction:+.4f}<0, 反转alpha")

            scored = scored.select(["symbol", alpha_col])

            if species_cfg and species_cfg.layer == "hunter":
                scored = cls._apply_hunter_constraints(scored, species_cfg)

            species_alphas[species_id] = scored

        return species_alphas, ic_cache

    @classmethod
    def _precompute_ic_direction(cls, cs_df: pl.DataFrame) -> Dict[str, float]:
        """预计算各物种alpha_score与excess_return_1d的IC方向。

        加载近N天CS数据，计算每个物种alpha_score的IC。
        cs_df是单日数据，需要加载多日数据来计算IC。

        返回: {species_id: mean_ic}
        """
        from trainer.ecology.species.species_archive import SpeciesArchive
        from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
        from trainer.ecology.species.species_config import SPECIES_REGISTRY

        try:
            from core.path_guard import PathGuard
            current_date = cs_df["date"].max()
            if current_date is None:
                return {}

            label_dir = PathGuard.get_project_root() / "storage" / "labels" / "daily"
            if not label_dir.exists():
                return {}

            y, m = int(current_date.year), int(current_date.month)
            cs_path = PathGuard.get_cs_path("daily", year=y, month=m)
            parquet_file = cs_path / "data.parquet"
            if not parquet_file.exists():
                return {}

            month_cs = PathGuard.read_parquet(str(parquet_file))
            drop_cols = [c for c in ["year", "month"] if c in month_cs.columns]
            if drop_cols:
                month_cs = month_cs.drop(drop_cols)

            cs_dates = set(month_cs["date"].unique().to_list())
            label_df = pl.scan_parquet(str(label_dir) + "/**/*.parquet").filter(
                pl.col("date").is_in(cs_dates)
            ).select(["date", "symbol", "excess_return_1d"]).collect()
            if label_df.is_empty() or "excess_return_1d" not in label_df.columns:
                return {}
        except Exception as e:
            logger.debug(f"IC方向预计算数据加载失败: {e}")
            return {}

        champions = SpeciesArchive.load_all_champions()
        ic_directions = {}

        for species_id, genome in champions.items():
            species_cfg = SPECIES_REGISTRY.get(species_id)
            factor_weights = PortfolioReplay._build_factor_weights(
                genome, month_cs.columns,
                allowed_groups=species_cfg.allowed_factor_groups if species_cfg else None
            )
            if not factor_weights:
                continue

            alpha_df = PortfolioReplay._apply_alpha_score_vectorized(
                month_cs, factor_weights, genome.cs_genome.rank_method
            )

            if "alpha_score" not in alpha_df.columns:
                continue

            merged = alpha_df.select(["date", "symbol", "alpha_score"]).join(
                label_df, on=["date", "symbol"], how="inner"
            ).drop_nulls(subset=["alpha_score", "excess_return_1d"])

            if merged.is_empty():
                continue

            ic_df = merged.group_by("date").agg(
                pl.corr("alpha_score", "excess_return_1d", method="spearman").alias("ic")
            ).filter(pl.col("ic").is_not_null())

            ic_vals = ic_df["ic"].to_numpy()
            if len(ic_vals) > 0:
                mean_ic = float(np.mean(ic_vals))
                ic_directions[species_id] = mean_ic
                logger.debug(f"  IC方向: {species_id} IC={mean_ic:+.4f} ({'✓正' if mean_ic > 0 else '✗负，将反转'})")

        return ic_directions

    @classmethod
    def _get_validity_results(cls, cs_df: pl.DataFrame) -> Dict:
        """获取物种Alpha验证结果，使用缓存避免重复计算。"""
        import json
        from core.path_guard import PathGuard as PG
        cache_dir = PG.get_project_root() / "storage" / "web_cache"
        cache_path = cache_dir / "alpha_validation.json"

        if cache_path.exists():
            try:
                data = json.loads(PG.read_bytes(str(cache_path)))
                results = {}
                for sid, d in data.items():
                    from engines.acos.alpha_validity import ValidationResult
                    r = ValidationResult(
                        species_id=sid,
                        mean_ic=d.get("mean_ic", 0.0),
                        icir=d.get("icir", 0.0),
                        win_rate=d.get("win_rate", 0.0),
                        status=d.get("status", "FAIL"),
                    )
                    results[sid] = r
                return results
            except Exception:
                pass

        from engines.acos.alpha_validity import AlphaValidityEngine
        results = AlphaValidityEngine.validate_all(cs_df)
        AlphaValidityEngine.save_validation_results(results)
        return results

    @classmethod
    def _apply_hunter_constraints(cls, scored: pl.DataFrame,
                                  species_cfg) -> pl.DataFrame:
        """Hunter物种约束 — 软降权而非硬删除，保留大盘股但大幅降权。"""
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is None or "float_market_cap" not in meta.columns:
                return scored

            scored = scored.join(
                meta.select(["symbol", "size_class", "in_hs300", "float_market_cap"]),
                on="symbol", how="left"
            )

            alpha_col = f"alpha_{species_cfg.species_id}"
            if alpha_col not in scored.columns:
                scored = scored.drop(["size_class", "in_hs300", "float_market_cap"])
                return scored

            constraints = species_cfg.hunter_constraints or {}

            ban_classes = constraints.get("ban_size_classes", [])
            penalty = (
                pl.when(pl.col("size_class").is_in(ban_classes)).then(0.1)
                .otherwise(1.0)
            )

            ban_top_n = constraints.get("ban_top_n_by_cap", 300)
            top_n_symbols = set(
                meta.sort("float_market_cap", descending=True)
                .head(ban_top_n)["symbol"].to_list()
            )
            penalty = penalty * pl.when(
                pl.col("symbol").is_in(top_n_symbols)
            ).then(0.2).otherwise(1.0)

            max_mcap = constraints.get("max_single_market_cap_wan", 20000000)
            penalty = penalty * pl.when(
                pl.col("float_market_cap") > max_mcap
            ).then(0.1).otherwise(1.0)

            max_hs300 = constraints.get("max_hs300_ratio", 1.0)
            if max_hs300 < 1.0 and "in_hs300" in scored.columns:
                hs300_penalty = pl.when(
                    pl.col("in_hs300") == 1
                ).then(max_hs300).otherwise(1.0)
                penalty = penalty * hs300_penalty

            scored = scored.with_columns(
                (pl.col(alpha_col) * penalty).alias(alpha_col)
            )

            scored = scored.drop(["size_class", "in_hs300", "float_market_cap"])
        except Exception as e:
            logger.warning(f"Hunter约束异常[{species_cfg.species_id}]: {e}")

        return scored

    @classmethod
    def _construct_portfolio(cls, species_alphas: Dict[str, pl.DataFrame],
                            cs_df: pl.DataFrame,
                            snapshot: MarketSnapshot,
                            ic_cache: Dict[str, float] = None) -> pl.DataFrame:
        """Portfolio Construction: FinalAlpha = Σ(CivilizationWeight × SpeciesWeight × IC_Weight × SpeciesAlpha)

        IC加权: 每个物种的权重乘以其IC绝对值，IC越高的物种贡献越大。
        低IC物种（|IC|<0.01）降权到0.1，防止噪声稀释信号。
        """
        if not species_alphas:
            return cs_df.select(["symbol"]).with_columns(pl.lit(0.0).alias("final_alpha"))

        core_species = {"trend_follower", "mean_reverter", "defensive",
                        "volatility_harvester", "momentum_rider", "crisis_survivor"}
        core_w = snapshot.civilization_allocation.get("core_weight", 0.3)
        hunter_w = snapshot.civilization_allocation.get("hunter_weight", 0.7)

        ic_weights = {}
        if ic_cache:
            for sid, ic_val in ic_cache.items():
                if np.isnan(ic_val):
                    ic_weights[sid] = 0.1
                else:
                    abs_ic = abs(ic_val)
                    ic_weights[sid] = max(abs_ic, 0.01)
            total_ic = sum(ic_weights.values())
            if total_ic > 0:
                ic_weights = {sid: w / total_ic * len(ic_weights) for sid, w in ic_weights.items()}

        merged = None
        for species_id, scored in species_alphas.items():
            species_weight = snapshot.species_weights.get(species_id, 0.0)
            if species_weight <= 0:
                continue

            civ_weight = core_w if species_id in core_species else hunter_w
            total_weight = civ_weight * species_weight

            if ic_weights:
                ic_w = ic_weights.get(species_id, 1.0)
                total_weight *= ic_w

            alpha_col = f"alpha_{species_id}"
            if alpha_col not in scored.columns:
                continue

            weighted = scored.with_columns(
                (pl.col(alpha_col) * total_weight).alias(f"weighted_{species_id}")
            ).select(["symbol", f"weighted_{species_id}"])

            if merged is None:
                merged = weighted
            else:
                merged = merged.join(weighted, on="symbol", how="left", suffix=f"_{species_id}")
                extra_sym = [c for c in merged.columns if c.startswith("symbol_")]
                if extra_sym:
                    merged = merged.drop(extra_sym)

        if merged is None or merged.is_empty():
            return cs_df.select(["symbol"]).with_columns(pl.lit(0.0).alias("final_alpha"))

        weighted_cols = [c for c in merged.columns if c.startswith("weighted_")]
        exprs = [pl.col(c).fill_null(0.0) for c in weighted_cols]
        if not exprs:
            return cs_df.select(["symbol"]).with_columns(pl.lit(0.0).alias("final_alpha"))

        combined = exprs[0]
        for e in exprs[1:]:
            combined = combined + e

        merged = merged.with_columns(combined.alias("final_alpha"))
        merged = merged.select(["symbol", "final_alpha"])

        score_min = merged["final_alpha"].min()
        score_max = merged["final_alpha"].max()
        score_range = score_max - score_min
        if score_range > 1e-8:
            merged = merged.with_columns(
                ((pl.col("final_alpha") - score_min) / score_range).alias("final_alpha")
            )

        return merged

    @classmethod
    def _apply_theme_overlay(cls, final_alpha: pl.DataFrame,
                             snapshot: MarketSnapshot) -> pl.DataFrame:
        """Theme Overlay: 多主题加权影响最终排序。

        不再只看lead_theme，而是:
        1. 加载全部主题暴露度
        2. 根据MarketSnapshot的主题强度加权
        3. 每只股票的主题得分 = Σ(theme_exposure × theme_strength)
        """
        try:
            from engines.ecology.theme_engine import ThemeEngine
            theme_map = ThemeEngine.load_theme_exposure()
            if theme_map is None:
                return final_alpha

            theme_cols = [c for c in theme_map.columns if c.startswith("theme_")]
            if not theme_cols:
                return final_alpha

            theme_strength = cls._get_theme_strength(snapshot)

            theme_subset = theme_map.select(["symbol"] + theme_cols)
            final_alpha = final_alpha.join(theme_subset, on="symbol", how="left")

            weighted_theme = pl.lit(0.0)
            n_active = 0
            for tc in theme_cols:
                theme_name = tc.replace("theme_", "")
                strength = theme_strength.get(theme_name, 0.0)
                if strength > 0:
                    weighted_theme = weighted_theme + pl.col(tc).fill_null(0.0) * strength
                    n_active += 1

            if n_active > 0:
                weighted_theme = weighted_theme / n_active
                final_alpha = final_alpha.with_columns(
                    (pl.col("final_alpha") + weighted_theme * cls.THEME_BONUS).alias("final_alpha")
                )

            final_alpha = final_alpha.drop(theme_cols)

        except Exception:
            pass

        return final_alpha

    @classmethod
    def _get_theme_strength(cls, snapshot: MarketSnapshot) -> Dict[str, float]:
        """从MarketSnapshot提取主题强度。"""
        strength = {}
        if snapshot.lead_theme:
            strength[snapshot.lead_theme] = 1.0
        if snapshot.secondary_theme:
            strength[snapshot.secondary_theme] = 0.6
        try:
            if hasattr(snapshot, 'theme_scores') and snapshot.theme_scores:
                for name, score in snapshot.theme_scores.items():
                    if name not in strength:
                        strength[name] = score * 0.3
        except Exception:
            pass
        return strength

    @classmethod
    def _apply_size_overlay(cls, final_alpha: pl.DataFrame) -> pl.DataFrame:
        """Size Overlay: 基于size_class的微调（加法），避免乘法导致小盘股独占。"""
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is None or "size_class" not in meta.columns:
                return final_alpha

            size_data = meta.select(["symbol", "size_class"])
            final_alpha = final_alpha.join(size_data, on="symbol", how="left")

            size_adj = (
                pl.when(pl.col("size_class") == "micro_cap").then(cls.SIZE_ADJUSTMENT["micro_cap"])
                .when(pl.col("size_class") == "small_cap").then(cls.SIZE_ADJUSTMENT["small_cap"])
                .when(pl.col("size_class") == "mid_cap").then(cls.SIZE_ADJUSTMENT["mid_cap"])
                .when(pl.col("size_class") == "large_cap").then(cls.SIZE_ADJUSTMENT["large_cap"])
                .when(pl.col("size_class") == "mega_cap").then(cls.SIZE_ADJUSTMENT["mega_cap"])
                .otherwise(0.0)
            )

            final_alpha = final_alpha.with_columns(
                (pl.col("final_alpha") + size_adj).alias("final_alpha")
            )
            final_alpha = final_alpha.drop(["size_class"])

        except Exception:
            pass

        return final_alpha

    @classmethod
    def _apply_quality_overlay(cls, final_alpha: pl.DataFrame) -> pl.DataFrame:
        """Quality Overlay: 基本面加分。

        利润同比>30% + ROE>15% + 现金流为正 + 负债率合理 → 加分
        """
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is None:
                return final_alpha

            quality_cols = [c for c in ["profit_yoy", "roe", "cashflow", "asset_liability_ratio"]
                           if c in meta.columns]
            if not quality_cols:
                return final_alpha

            quality_data = meta.select(["symbol"] + quality_cols)
            final_alpha = final_alpha.join(quality_data, on="symbol", how="left")

            quality_score = pl.lit(0.0)
            if "profit_yoy" in quality_cols:
                quality_score = quality_score + pl.when(
                    pl.col("profit_yoy") > 30
                ).then(0.25).otherwise(0.0)
            if "roe" in quality_cols:
                quality_score = quality_score + pl.when(
                    pl.col("roe") > 15
                ).then(0.25).otherwise(0.0)
            if "cashflow" in quality_cols:
                quality_score = quality_score + pl.when(
                    pl.col("cashflow") > 0
                ).then(0.25).otherwise(0.0)
            if "asset_liability_ratio" in quality_cols:
                quality_score = quality_score + pl.when(
                    (pl.col("asset_liability_ratio") > 10) & (pl.col("asset_liability_ratio") < 70)
                ).then(0.25).otherwise(0.0)

            final_alpha = final_alpha.with_columns(
                (pl.col("final_alpha") + quality_score * cls.QUALITY_BONUS_WEIGHT).alias("final_alpha")
            )
            final_alpha = final_alpha.drop(quality_cols)

        except Exception:
            pass

        return final_alpha

    # === Stage 2: Fine Screening Methods ===

    @classmethod
    def _fine_screen(cls, coarse_top: pl.DataFrame, cs_df: pl.DataFrame,
                     species_alphas: Dict[str, pl.DataFrame],
                     date_str: str, snapshot: MarketSnapshot,
                     n: int) -> List[Dict]:
        """Stage 2 精筛: 过滤式选股 — 只选有多重确认信号的股票。

        核心思路: IC信号在Top200有效，但Top20太窄信号不足。
        用多重过滤只保留有强确认信号的股票，逐级放宽。

        过滤层级（逐级放宽）:
        Tier 1: IC前50 + 正向事件 + 放量(vol/mavol5>1.3)
        Tier 2: IC前100 + 正向事件
        Tier 3: IC前100 + 放量 + 多物种共识(>=2物种推荐)
        Tier 4: IC前150 + 正向事件
        Tier 5: IC排名填充

        每个Tier内按 IC×事件乘数 排序，确保最强信号优先入选。
        """
        candidates = coarse_top["symbol"].to_list()
        if len(candidates) <= n:
            return [{"rank": i + 1, "symbol": sym, "score": float(row["final_alpha"])}
                    for i, row in enumerate(coarse_top.iter_rows(named=True))]

        # 1. IC排名
        ic_ranked = coarse_top.sort("final_alpha", descending=True).with_columns(
            pl.lit(0).alias("ic_rank")
        ).with_columns(
            (pl.arange(0, pl.len()).cast(pl.Float64) + 1).alias("ic_rank")
        )
        ic_rank_map = {row["symbol"]: int(row["ic_rank"]) for row in ic_ranked.iter_rows(named=True)}
        ic_score_map = {row["symbol"]: float(row["final_alpha"]) for row in coarse_top.iter_rows(named=True)}

        # 2. 临界事件
        event_overlay = cls._load_critical_overlay(date_str)
        positive_events = {sym: mult for sym, mult in event_overlay.items() if mult > 1.0}

        # 3. 量价数据
        candidate_cs = cs_df.filter(pl.col("symbol").is_in(candidates))
        vol_ratio_map = {}
        if "vol" in candidate_cs.columns and "mavol5" in candidate_cs.columns:
            for row in candidate_cs.select(["symbol", "vol", "mavol5"]).iter_rows(named=True):
                vol_ratio_map[row["symbol"]] = float(row["vol"]) / (float(row["mavol5"]) + 1e-8)

        # 4. 共识度
        consensus = cls._compute_consensus(candidates, species_alphas)
        n_species = max(len(species_alphas), 1)
        consensus_count = {}
        for sym, score in consensus.items():
            consensus_count[sym] = round(score * n_species)

        # 5. 过滤式选股
        selected = []
        selected_syms = set()

        def _add_stock(sym, tier):
            if sym in selected_syms:
                return
            ic_score = ic_score_map.get(sym, 0.0)
            event_mult = positive_events.get(sym, 1.0)
            score = ic_score * event_mult
            selected.append({
                "symbol": sym,
                "score": score,
                "tier": tier,
                "event_mult": event_mult,
            })
            selected_syms.add(sym)

        # Tier 1: IC前50 + 正向事件 + 放量
        for sym in candidates:
            if len(selected_syms) >= n:
                break
            if ic_rank_map.get(sym, 999) > 50:
                continue
            if sym not in positive_events:
                continue
            if vol_ratio_map.get(sym, 0) < 1.3:
                continue
            _add_stock(sym, 1)

        # Tier 2: IC前100 + 正向事件
        if len(selected_syms) < n:
            for sym in candidates:
                if len(selected_syms) >= n:
                    break
                if ic_rank_map.get(sym, 999) > 100:
                    continue
                if sym not in positive_events:
                    continue
                _add_stock(sym, 2)

        # Tier 3: IC前100 + 放量 + 多物种共识
        if len(selected_syms) < n:
            for sym in candidates:
                if len(selected_syms) >= n:
                    break
                if ic_rank_map.get(sym, 999) > 100:
                    continue
                if vol_ratio_map.get(sym, 0) < 1.2:
                    continue
                if consensus_count.get(sym, 0) < 2:
                    continue
                _add_stock(sym, 3)

        # Tier 4: IC前150 + 正向事件
        if len(selected_syms) < n:
            for sym in candidates:
                if len(selected_syms) >= n:
                    break
                if ic_rank_map.get(sym, 999) > 150:
                    continue
                if sym not in positive_events:
                    continue
                _add_stock(sym, 4)

        # Tier 5: IC排名填充
        if len(selected_syms) < n:
            for sym in candidates:
                if len(selected_syms) >= n:
                    break
                _add_stock(sym, 5)

        # 按tier优先，同tier按score排序
        selected.sort(key=lambda x: (x["tier"], -x["score"]))

        # 取TopN*3供Diversification
        top_candidates = selected[:n * 3]

        result = []
        for i, r in enumerate(top_candidates):
            result.append({
                "rank": i + 1,
                "symbol": r["symbol"],
                "score": round(r["score"], 4),
            })

        tier_counts = {}
        for r in selected[:n]:
            tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1
        n_with_event = sum(1 for r in selected[:n] if r["event_mult"] > 1.0)
        logger.info(f"  Stage2 精筛: {n} selected, tiers={tier_counts}, "
                     f"{n_with_event} with events")

        return result

    @classmethod
    def _load_critical_overlay(cls, date_str: str) -> Dict[str, float]:
        """加载当日Critical/Propagation事件，生成intensity加权的评分乘数。

        ACOS 3.0 事件名映射 (CriticalEventEngine输出):
        - compression_setup: 压缩蓄能, 突破前兆
        - decel_bull_{factor}: 看涨减速, 反转前的刹车信号
        - decel_bear_{factor}: 看跌减速
        - div_build_bull_{factor}: 看涨背离正在形成
        - div_build_bear_{factor}: 看跌背离正在形成
        - sync_bull: 看涨临界同步 (多因子同时进入临界setup)
        - sync_bear: 看跌临界同步

        乘数规则（基础乘数，实际乘数 = 1 + (base - 1) * intensity）：
        - compression_setup: 2.0x — 低波动储能，突破前兆
        - decel_bull_*: 1.5x — 看涨减速(反转前兆)
        - decel_bear_*: 0.6x — 看跌减速(回落前兆)
        - div_build_bull_*: 2.5x — 看涨背离正在形成(强反弹信号)
        - div_build_bear_*: 0.4x — 看跌背离正在形成(强回落信号)
        - sync_bull: 3.0x — 看涨临界同步(最强领先信号)
        - sync_bear: 0.3x — 看跌临界同步
        - Propagation_expanding: 1.8x — 异动扩散
        - Propagation_leader: 2.0x — 领先异动股
        - Propagation_follower: 2.5x — 跟随异动股（核心买入信号）

        多个事件叠加时取最大乘数。
        """
        BASE_MULTIPLIERS = {
            # ACOS 3.0 Critical Events (LEADING signals)
            "compression_setup": 2.0,
            "decel_bull": 1.5,
            "decel_bear": 0.6,
            "div_build_bull": 2.5,
            "div_build_bear": 0.4,
            "sync_bull": 3.0,
            "sync_bear": 0.3,
            # Propagation Events
            "propagation_expanding": 1.8,
            "propagation_leader": 2.0,
            "propagation_follower": 2.5,
        }

        def _effective_mult(base: float, intensity: float) -> float:
            if base >= 1.0:
                return 1.0 + (base - 1.0) * intensity
            else:
                return 1.0 - (1.0 - base) * intensity

        def _match_multiplier(event_name: str) -> float:
            """从事件名匹配基础乘数, 支持因子后缀"""
            for key, mult in BASE_MULTIPLIERS.items():
                if event_name == key or event_name.startswith(key + "_") or event_name.startswith(key):
                    return mult
            return 1.0

        stock_multipliers = {}

        try:
            from trainer.genome.critical_event_engine import CriticalEventEngine
            critical_df = CriticalEventEngine.load_events(
                start_date=date_str, end_date=date_str
            )
            if critical_df is not None and not critical_df.is_empty():
                for row in critical_df.iter_rows(named=True):
                    code = row.get("code", "")
                    event_name = row.get("event_name", "")
                    intensity = row.get("intensity", 0.5) or 0.5

                    base = _match_multiplier(event_name)
                    mult = _effective_mult(base, intensity)
                    if code in stock_multipliers:
                        stock_multipliers[code] = max(stock_multipliers[code], mult)
                    else:
                        stock_multipliers[code] = mult
        except Exception as e:
            logger.debug(f"Critical events load failed: {e}")

        try:
            from trainer.genome.propagation_event_engine import PropagationEventEngine
            prop_df = PropagationEventEngine.load_events(
                start_date=date_str, end_date=date_str
            )
            if prop_df is not None and not prop_df.is_empty():
                for row in prop_df.iter_rows(named=True):
                    code = row.get("code", "")
                    event_name = row.get("event_name", "")
                    intensity = row.get("intensity", 0.5) or 0.5

                    base = _match_multiplier(event_name)
                    mult = _effective_mult(base, intensity)
                    if code in stock_multipliers:
                        stock_multipliers[code] = max(stock_multipliers[code], mult)
                    else:
                        stock_multipliers[code] = mult
        except Exception as e:
            logger.debug(f"Propagation events load failed: {e}")

        return stock_multipliers

    @classmethod
    def _compute_consensus(cls, candidates: List[str],
                           species_alphas: Dict[str, pl.DataFrame]) -> Dict[str, float]:
        """计算多物种共识度: 被多少物种同时推荐(排名前10%)。

        共识度得分 = 推荐物种数 / 总物种数, 归一化到[0,1]
        """
        if not species_alphas:
            return {sym: 0.0 for sym in candidates}

        n_species = len(species_alphas)
        consensus_counts = {sym: 0 for sym in candidates}

        for species_id, scored in species_alphas.items():
            alpha_col = f"alpha_{species_id}"
            if alpha_col not in scored.columns:
                continue

            # 只看候选股
            sub = scored.filter(pl.col("symbol").is_in(candidates))
            if sub.height < 5:
                continue

            # 排名前10%的股票视为该物种推荐
            threshold = sub[alpha_col].quantile(0.90)
            if threshold is not None:
                recommended = set(
                    sub.filter(pl.col(alpha_col) >= threshold)["symbol"].to_list()
                )
                for sym in recommended:
                    if sym in consensus_counts:
                        consensus_counts[sym] += 1

        # 归一化到[0,1]
        consensus = {}
        for sym in candidates:
            consensus[sym] = consensus_counts.get(sym, 0) / max(n_species, 1)

        return consensus

    @classmethod
    def _select_top20(cls, final_alpha: pl.DataFrame, n: int) -> List[Dict]:
        ranked = final_alpha.sort("final_alpha", descending=True).head(n * 3)
        result = []
        for i, row in enumerate(ranked.iter_rows(named=True)):
            result.append({
                "rank": i + 1,
                "symbol": row["symbol"],
                "score": round(float(row["final_alpha"]), 4),
            })
        return result

    @classmethod
    def _apply_diversification(cls, top20: List[Dict], n: int,
                                species_alphas: Dict[str, pl.DataFrame] = None,
                                snapshot: MarketSnapshot = None) -> List[Dict]:
        """Diversification Overlay: 物种配额 + 行业/主题分散化。

        两阶段选股:
        1. 物种配额：每个活跃物种至少贡献1个席位（取该物种alpha最高的股票）
        2. 自由竞争：剩余席位按final_alpha排序填充
        3. 行业/主题分散：同行业≤3只，同主题≤4只
        """
        if len(top20) <= n:
            return top20

        industry_map = {}
        theme_map = {}
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is not None and "industry_name" in meta.columns:
                for row in meta.iter_rows(named=True):
                    industry_map[row["symbol"]] = row.get("industry_name", "")
        except Exception:
            pass

        try:
            from engines.ecology.theme_engine import ThemeEngine
            tm = ThemeEngine.load_theme_exposure()
            if tm is not None:
                theme_cols = [c for c in tm.columns if c.startswith("theme_")]
                for row in tm.iter_rows(named=True):
                    top_themes = []
                    for tc in theme_cols:
                        val = row.get(tc, 0) or 0
                        if val > 0.3:
                            top_themes.append(tc.replace("theme_", ""))
                    theme_map[row["symbol"]] = top_themes
        except Exception:
            pass

        quota_selected = set()
        selected = []
        industry_counts = {}
        theme_counts = {}

        if species_alphas and snapshot:
            for species_id, scored in species_alphas.items():
                if species_id not in snapshot.species_weights:
                    continue
                alpha_col = f"alpha_{species_id}"
                if alpha_col not in scored.columns:
                    continue

                top_for_species = scored.sort(alpha_col, descending=True)
                for row in top_for_species.iter_rows(named=True):
                    sym = row["symbol"]
                    if sym in quota_selected:
                        continue
                    ind = industry_map.get(sym, "")
                    themes = theme_map.get(sym, [])
                    ind_ok = not ind or industry_counts.get(ind, 0) < cls.DIVERSIFY_MAX_SAME_INDUSTRY
                    theme_ok = all(theme_counts.get(t, 0) < cls.DIVERSIFY_MAX_SAME_THEME for t in themes)
                    if ind_ok and theme_ok:
                        score_row = next((r for r in top20 if r["symbol"] == sym), None)
                        if score_row:
                            quota_selected.add(sym)
                            selected.append({
                                "rank": 0,
                                "symbol": sym,
                                "score": score_row["score"],
                                "_quota_species": species_id,
                            })
                            if ind:
                                industry_counts[ind] = industry_counts.get(ind, 0) + 1
                            for t in themes:
                                theme_counts[t] = theme_counts.get(t, 0) + 1
                            break

        species_alpha_cols = {}
        if species_alphas:
            for sid, sdf in species_alphas.items():
                ac = f"alpha_{sid}"
                if ac in sdf.columns:
                    species_alpha_cols[sid] = {row["symbol"]: row[ac] for row in sdf.select(["symbol", ac]).iter_rows(named=True)}

        for r in top20:
            if len(selected) >= n:
                break
            sym = r["symbol"]
            if sym in quota_selected:
                continue

            ind = industry_map.get(sym, "")
            themes = theme_map.get(sym, [])

            ind_count = industry_counts.get(ind, 0)
            if ind and ind_count >= cls.DIVERSIFY_MAX_SAME_INDUSTRY:
                continue

            theme_ok = True
            for t in themes:
                if theme_counts.get(t, 0) >= cls.DIVERSIFY_MAX_SAME_THEME:
                    theme_ok = False
                    break
            if not theme_ok:
                continue

            best_sid = ""
            best_alpha = -999.0
            for sid, sym_alphas in species_alpha_cols.items():
                a = sym_alphas.get(sym)
                if a is not None and a > best_alpha:
                    best_alpha = a
                    best_sid = sid
            r["_quota_species"] = best_sid

            selected.append(r)
            quota_selected.add(sym)
            if ind:
                industry_counts[ind] = ind_count + 1
            for t in themes:
                theme_counts[t] = theme_counts.get(t, 0) + 1

        if len(selected) < n:
            selected_syms = {r["symbol"] for r in selected}
            for r in top20:
                if r["symbol"] not in selected_syms:
                    selected.append(r)
                    if len(selected) >= n:
                        break

        for i, r in enumerate(selected):
            r["rank"] = i + 1

        return selected

    @classmethod
    def _enrich_metadata(cls, top20: List[Dict], date_str: str) -> List[Dict]:
        """补充名称/收盘价/市值/行业/主题等元数据。"""
        symbols = [r["symbol"] for r in top20]
        if not symbols:
            return top20

        name_map = {}
        try:
            from engines.universe.symbol_name_map import SymbolNameMap
            snm = SymbolNameMap()
            snm.load()
            name_map = {s: snm.get_name(s) or "" for s in symbols}
        except Exception:
            pass

        stock_meta = {}
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is not None:
                meta_subset = meta.filter(pl.col("symbol").is_in(symbols))
                for row in meta_subset.iter_rows(named=True):
                    info = {}
                    for key in ["size_class", "industry_name", "in_hs300", "in_zz1000",
                                "float_market_cap", "pe_ttm", "pb", "roe", "profit_yoy"]:
                        if key in row and row[key] is not None:
                            info[key] = row[key]
                    stock_meta[row["symbol"]] = info
        except Exception:
            pass

        theme_info = {}
        try:
            from engines.ecology.theme_engine import ThemeEngine
            theme_map = ThemeEngine.load_theme_exposure()
            if theme_map is not None:
                theme_subset = theme_map.filter(pl.col("symbol").is_in(symbols))
                theme_cols = [c for c in theme_subset.columns if c.startswith("theme_")]
                for row in theme_subset.iter_rows(named=True):
                    scored = [(c.replace("theme_", ""), float(row[c] or 0)) for c in theme_cols]
                    scored.sort(key=lambda x: x[1], reverse=True)
                    top2 = [name for name, score in scored[:2] if score > 0.1]
                    theme_info[row["symbol"]] = ",".join(top2)
        except Exception:
            pass

        pick_prices = cls._get_pick_prices(symbols, date_str)
        latest_prices = cls._get_latest_prices(symbols)

        streak_map = cls._compute_streaks(date_str, symbols)
        freshness_map = cls._compute_freshness(date_str, symbols, streak_map)

        species_display = {}
        try:
            from trainer.ecology.species.species_config import SPECIES_REGISTRY
            for sid, cfg in SPECIES_REGISTRY.items():
                species_display[sid] = cfg.display_name
        except Exception:
            pass

        for r in top20:
            sym = r["symbol"]
            meta_info = stock_meta.get(sym, {})
            r["name"] = name_map.get(sym, "")
            r["size_class"] = meta_info.get("size_class", "")
            r["industry"] = meta_info.get("industry_name", "")
            r["in_hs300"] = bool(meta_info.get("in_hs300", False))
            r["float_market_cap"] = meta_info.get("float_market_cap")
            r["top_themes"] = theme_info.get(sym, "")
            r["pick_close"] = pick_prices.get(sym)
            r["latest_close"] = latest_prices.get(sym)
            if r["pick_close"] and r["latest_close"] and r["pick_close"] > 0:
                r["change_pct"] = round(
                    (r["latest_close"] - r["pick_close"]) / r["pick_close"] * 100, 2
                )
            else:
                r["change_pct"] = None
            r["streak"] = streak_map.get(sym, 0) + 1
            r["is_new"] = r["streak"] == 1
            r["freshness"] = round(freshness_map.get(sym, 0.0), 3)

            quota_sid = r.pop("_quota_species", "")
            r["species"] = species_display.get(quota_sid, quota_sid) if quota_sid else ""

        return top20

    @classmethod
    def _get_pick_prices(cls, symbols: List[str], date_str: str) -> Dict[str, float]:
        try:
            from datetime import date as date_type
            from core.path_guard import PathGuard
            y, m, d = date_str.split("-")
            target_date = date_type(int(y), int(m), int(d))
            raw_path = PathGuard.get_raw_path("daily")
            year_dir = raw_path / f"year={y}" / f"month={m}"
            if not year_dir.exists():
                return {}
            import polars as pl
            df = PathGuard.read_parquet(str(year_dir / "data.parquet"))
            day_data = df.filter(
                (pl.col("date") == target_date) & (pl.col("symbol").is_in(symbols))
            )
            if day_data.is_empty():
                return {}
            return {row["symbol"]: float(row["close"]) for row in day_data.iter_rows(named=True)}
        except Exception:
            return {}

    @classmethod
    def _get_latest_prices(cls, symbols: List[str]) -> Dict[str, float]:
        try:
            from core.path_guard import PathGuard
            import polars as pl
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
            latest_date = df["date"].max()
            day_data = df.filter(
                (pl.col("date") == latest_date) & (pl.col("symbol").is_in(symbols))
            )
            if day_data.is_empty():
                return {}
            return {row["symbol"]: float(row["close"]) for row in day_data.iter_rows(named=True)}
        except Exception:
            return {}

    @classmethod
    def _extract_species_detail(cls, species_alphas: Dict[str, pl.DataFrame],
                                top20: List[Dict]) -> Dict[str, Dict]:
        """提取Top20股票在各物种的Alpha明细。"""
        symbols = [r["symbol"] for r in top20]
        detail = {}
        for species_id, scored in species_alphas.items():
            alpha_col = f"alpha_{species_id}"
            if alpha_col not in scored.columns:
                continue
            subset = scored.filter(pl.col("symbol").is_in(symbols))
            for row in subset.iter_rows(named=True):
                sym = row["symbol"]
                if sym not in detail:
                    detail[sym] = {}
                detail[sym][species_id] = round(float(row[alpha_col]), 4)
        return detail

    @classmethod
    def _compute_theme_exposure(cls, top20: List[Dict]) -> Dict[str, float]:
        theme_counts = {}
        for r in top20:
            themes = r.get("top_themes", "")
            if not themes:
                continue
            for t in themes.split(","):
                t = t.strip()
                if t:
                    theme_counts[t] = theme_counts.get(t, 0) + 1
        total = sum(theme_counts.values()) or 1
        return {t: round(c / total, 3) for t, c in sorted(theme_counts.items(), key=lambda x: -x[1])}

    @classmethod
    def _compute_size_exposure(cls, top20: List[Dict]) -> Dict[str, float]:
        size_counts = {}
        for r in top20:
            sc = r.get("size_class", "unknown")
            if sc:
                size_counts[sc] = size_counts.get(sc, 0) + 1
        total = sum(size_counts.values()) or 1
        return {s: round(c / total, 3) for s, c in sorted(size_counts.items(), key=lambda x: -x[1])}

    @classmethod
    def _save_top20_history(cls, date_str: str, final_alpha: pl.DataFrame, n: int):
        """保存每日Top20/Top50历史记录，用于streak计算。"""
        try:
            from core.path_guard import PathGuard
            ranked = final_alpha.sort("final_alpha", descending=True)
            top20_syms = ranked.head(n)["symbol"].to_list()
            top50_syms = ranked.head(max(n * 3, 50))["symbol"].to_list()

            history_path = PathGuard.get_project_root() / "storage" / "ecology" / "civilization_top20_history.parquet"

            new_row = pl.DataFrame({
                "date": [date_str],
                "top20_symbols": [",".join(top20_syms)],
                "top50_symbols": [",".join(top50_syms)],
            })

            if history_path.exists():
                existing = PathGuard.read_parquet(history_path)
                existing = existing.filter(pl.col("date") != date_str)
                updated = pl.concat([existing, new_row], how="diagonal_relaxed")
            else:
                PathGuard.ensure_dir(history_path.parent)
                updated = new_row

            updated = updated.sort("date")
            PathGuard.write_parquet(updated, history_path)
        except Exception as e:
            logger.debug(f"保存Top20历史失败: {e}")

    @classmethod
    def _load_top20_history(cls) -> Optional[pl.DataFrame]:
        """加载Top20历史记录。"""
        try:
            from core.path_guard import PathGuard
            history_path = PathGuard.get_project_root() / "storage" / "ecology" / "civilization_top20_history.parquet"
            if not history_path.exists():
                return None
            return PathGuard.read_parquet(history_path)
        except Exception:
            return None

    @classmethod
    def _compute_streaks(cls, date_str: str, symbols: List[str]) -> Dict[str, int]:
        """计算连续上榜天数。

        规则:
        - 连续在Top20中 → streak+1
        - 不在Top20但在Top50中 → gap+1，streak暂停但不清零
        - 连续5个交易日不在Top20 → streak清零
        - gap期间重进Top50 → streak续计（gap清零但streak不清零）
        """
        try:
            history = cls._load_top20_history()
            if history is None or history.is_empty():
                return {sym: 0 for sym in symbols}

            all_dates = sorted(history["date"].to_list())
            prior_dates = [d for d in all_dates if str(d) < date_str]
            if not prior_dates:
                return {sym: 0 for sym in symbols}

            prior_dates = prior_dates[-30:]

            date_top20 = {}
            date_top50 = {}
            for d in prior_dates:
                row = history.filter(pl.col("date") == d)
                if row.is_empty():
                    continue
                t20_str = row["top20_symbols"][0]
                t50_str = row["top50_symbols"][0]
                date_top20[str(d)] = set(t20_str.split(",")) if t20_str else set()
                date_top50[str(d)] = set(t50_str.split(",")) if t50_str else set()

            streak_map = {sym: 0 for sym in symbols}
            gap_map = {sym: 0 for sym in symbols}

            for lookback_date in reversed(prior_dates):
                lb_key = str(lookback_date)
                t20 = date_top20.get(lb_key, set())
                t50 = date_top50.get(lb_key, set())

                for sym in symbols:
                    if sym in t20:
                        streak_map[sym] += 1
                        gap_map[sym] = 0
                    elif sym in t50:
                        gap_map[sym] += 1
                        if gap_map[sym] >= 5:
                            streak_map[sym] = 0
                            gap_map[sym] = 0
                    else:
                        gap_map[sym] += 1
                        if gap_map[sym] >= 5:
                            streak_map[sym] = 0
                            gap_map[sym] = 0

            return streak_map
        except Exception:
            return {sym: 0 for sym in symbols}

    @classmethod
    def rebuild(cls, snapshot_history=None) -> Dict:
        """学习 MarketSnapshot → Civilization Allocation 映射。

        加载snapshot_history（或构建），对每个唯一的(regime, risk_appetite, style)组合，
        基于历史物种表现计算最优Core/Hunter分配，保存到
        storage/ecology/civilization_allocation.parquet。

        Args:
            snapshot_history: 可选的snapshot历史DataFrame，为None时自动构建

        Returns:
            summary dict
        """
        import polars as pl
        from core.path_guard import PathGuard

        logger.info("CivilizationAllocator.rebuild() 开始...")

        if snapshot_history is None:
            logger.info("  加载snapshot历史...")
            hist_path = PathGuard.get_project_root() / "storage" / "market" / "market_snapshot_history.parquet"
            if not hist_path.exists():
                logger.info("  snapshot历史不存在，开始构建...")
                from engines.acos.market_snapshot import MarketSnapshotEngine
                MarketSnapshotEngine.rebuild_history()
            if hist_path.exists():
                snapshot_history = PathGuard.read_parquet(str(hist_path))
            else:
                logger.error("  无法获取snapshot历史")
                return {"status": "error", "message": "no snapshot history"}

        if snapshot_history is None or snapshot_history.is_empty():
            logger.error("  snapshot历史为空")
            return {"status": "error", "message": "empty snapshot history"}

        required_cols = ["market_regime", "risk_appetite", "style"]
        for col in required_cols:
            if col not in snapshot_history.columns:
                logger.error(f"  snapshot历史缺少列: {col}")
                return {"status": "error", "message": f"missing column {col}"}

        combos = snapshot_history.select(required_cols).unique()
        n_combos = combos.height
        logger.info(f"  发现 {n_combos} 个唯一(regime, risk_appetite, style)组合")

        allocation_rows = []
        for row in combos.iter_rows(named=True):
            regime = row["market_regime"]
            risk = row["risk_appetite"]
            style = row["style"]

            subset = snapshot_history.filter(
                (pl.col("market_regime") == regime)
                & (pl.col("risk_appetite") == risk)
                & (pl.col("style") == style)
            )

            n_days = subset.height

            if risk in ("risk_on",):
                core_weight = 0.50
                hunter_weight = 0.50
            elif risk == "risk_off":
                core_weight = 0.80
                hunter_weight = 0.20
            else:
                core_weight = 0.65
                hunter_weight = 0.35

            if regime in ("volatile",):
                core_weight = min(core_weight + 0.05, 0.90)
                hunter_weight = 1.0 - core_weight
            elif regime == "bull":
                hunter_weight = min(hunter_weight + 0.05, 0.60)
                core_weight = 1.0 - hunter_weight

            if "small" in style:
                hunter_weight = min(hunter_weight + 0.05, 0.60)
                core_weight = 1.0 - hunter_weight
            elif "large" in style or "defensive" in style:
                core_weight = min(core_weight + 0.05, 0.90)
                hunter_weight = 1.0 - core_weight

            allocation_rows.append({
                "market_regime": regime,
                "risk_appetite": risk,
                "style": style,
                "core_weight": round(core_weight, 2),
                "hunter_weight": round(hunter_weight, 2),
                "n_days": n_days,
            })

        alloc_df = pl.DataFrame(allocation_rows)

        output_dir = PathGuard.get_project_root() / "storage" / "ecology"
        PathGuard.ensure_dir(output_dir)
        PathGuard.write_parquet(alloc_df, output_dir / "civilization_allocation.parquet")

        logger.info(f"CivilizationAllocator.rebuild() 完成: "
                    f"{n_combos}个组合, 保存到 storage/ecology/civilization_allocation.parquet")

        return {
            "status": "ok",
            "n_combos": n_combos,
            "n_days_total": snapshot_history.height,
        }

    @classmethod
    def validate(cls, date_str: str = None) -> Dict:
        """验证当前Top20输出。

        构建指定日期的Top20，检查Theme/Size/Quality Overlay影响，
        计算市值分布，micro_cap>40%或mega_cap>30%时发出警告。

        Args:
            date_str: 目标日期，None则使用最新日期

        Returns:
            validation report dict
        """
        if date_str is None:
            try:
                from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
                cs_df = EvaluationPipeline._load_cs_data()
                drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
                if drop_cols:
                    cs_df = cs_df.drop(drop_cols)
                dates = sorted(cs_df["date"].unique().to_list())
                if not dates:
                    return {"status": "error", "message": "no CS dates"}
                date_str = str(dates[-1])
            except Exception as e:
                return {"status": "error", "message": f"cannot determine date: {e}"}

        logger.info(f"CivilizationAllocator.validate() 日期={date_str}")

        result = cls.build_top20(date_str)
        top20 = result.data

        if not top20:
            return {"status": "error", "message": "empty top20", "date": date_str}

        size_counts = {}
        for r in top20:
            sc = r.get("size_class", "unknown")
            size_counts[sc] = size_counts.get(sc, 0) + 1

        n = len(top20)
        size_dist = {s: round(c / n, 3) for s, c in size_counts.items()}

        warnings = []
        micro_pct = size_dist.get("micro_cap", 0.0)
        mega_pct = size_dist.get("mega_cap", 0.0)
        if micro_pct > 0.4:
            warnings.append(f"micro_cap占比{micro_pct:.0%}>40%，小盘暴露过高")
        if mega_pct > 0.3:
            warnings.append(f"mega_cap占比{mega_pct:.0%}>30%，超大盘暴露过高")

        theme_exp = result.theme_exposure
        size_exp = result.size_exposure

        snap = result.snapshot
        report = {
            "status": "ok",
            "date": date_str,
            "regime": snap.market_regime,
            "risk_appetite": snap.risk_appetite,
            "style": snap.style,
            "lead_theme": snap.lead_theme,
            "core_weight": snap.civilization_allocation.get("core_weight", 0.6),
            "hunter_weight": snap.civilization_allocation.get("hunter_weight", 0.4),
            "size_distribution": size_dist,
            "theme_exposure": theme_exp,
            "size_exposure": size_exp,
            "warnings": warnings,
            "n_top20": n,
        }

        if warnings:
            for w in warnings:
                logger.warning(f"  验证警告: {w}")
        else:
            logger.info(f"  验证通过: 市值分布合理")

        return report

    @classmethod
    def genesis(cls) -> Dict:
        """Civilization Genesis V1 — 全量重建流程。

        Step 1: Rebuild metadata (MetadataEngine.rebuild)
        Step 2: Rebuild meta factors (MetaFactorEngine.rebuild)
        Step 3: Rebuild MarketSnapshot history (MarketSnapshotEngine.rebuild_history)
        Step 4: Reset species (clear champions/elites/hall_of_fame)
        Step 5: Rebuild civilization allocation (cls.rebuild)
        Step 6: Validate (cls.validate)

        Returns:
            summary of all steps
        """
        logger.info("=" * 60)
        logger.info("Civilization Genesis V1 — 开始")
        logger.info("=" * 60)

        summary = {}

        # Step 1: Rebuild metadata
        logger.info("[1/6] Rebuilding metadata...")
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta_result = MetadataEngine.rebuild()
            summary["metadata"] = meta_result
            logger.info(f"  ✓ Metadata: {meta_result.get('n_stocks', 0)} stocks")
        except Exception as e:
            summary["metadata"] = {"status": "error", "message": str(e)}
            logger.error(f"  ✗ Metadata rebuild failed: {e}")

        # Step 2: Rebuild meta factors
        logger.info("[2/6] Rebuilding meta factors...")
        try:
            from engines.ecology.meta_factor_engine import MetaFactorEngine
            mf_result = MetaFactorEngine.rebuild()
            summary["meta_factors"] = mf_result
            logger.info(f"  ✓ Meta factors: {mf_result.get('n_rows', 0)} rows")
        except Exception as e:
            summary["meta_factors"] = {"status": "error", "message": str(e)}
            logger.error(f"  ✗ Meta factors rebuild failed: {e}")

        # Step 3: Rebuild MarketSnapshot history
        logger.info("[3/6] Rebuilding MarketSnapshot history...")
        try:
            from engines.acos.market_snapshot import MarketSnapshotEngine
            snap_result = MarketSnapshotEngine.rebuild_history()
            summary["snapshot_history"] = snap_result
            logger.info(f"  ✓ Snapshot history: {snap_result.get('n_dates', 0)} dates")
        except Exception as e:
            summary["snapshot_history"] = {"status": "error", "message": str(e)}
            logger.error(f"  ✗ Snapshot history rebuild failed: {e}")

        # Step 4: Reset species
        logger.info("[4/6] Resetting species...")
        try:
            from trainer.ecology.species.species_archive import SpeciesArchive
            reset_result = SpeciesArchive.reset_all()
            summary["species_reset"] = reset_result
            logger.info(f"  ✓ Species reset: {reset_result.get('files_removed', 0)} files removed")
        except Exception as e:
            summary["species_reset"] = {"status": "error", "message": str(e)}
            logger.error(f"  ✗ Species reset failed: {e}")

        # Step 5: Rebuild civilization allocation
        logger.info("[5/6] Rebuilding civilization allocation...")
        try:
            alloc_result = cls.rebuild()
            summary["civilization_allocation"] = alloc_result
            logger.info(f"  ✓ Allocation: {alloc_result.get('n_combos', 0)} combos")
        except Exception as e:
            summary["civilization_allocation"] = {"status": "error", "message": str(e)}
            logger.error(f"  ✗ Civilization allocation rebuild failed: {e}")

        # Step 6: Validate
        logger.info("[6/6] Validating...")
        try:
            val_result = cls.validate()
            summary["validation"] = val_result
            n_warnings = len(val_result.get("warnings", []))
            if n_warnings > 0:
                logger.warning(f"  ⚠ Validation: {n_warnings} warnings")
            else:
                logger.info(f"  ✓ Validation passed")
        except Exception as e:
            summary["validation"] = {"status": "error", "message": str(e)}
            logger.error(f"  ✗ Validation failed: {e}")

        logger.info("=" * 60)
        logger.info("Civilization Genesis V1 — 完成")
        logger.info("=" * 60)

        return summary

    @classmethod
    def _compute_freshness(cls, date_str: str, symbols: List[str],
                           streak_map: Dict[str, int]) -> Dict[str, float]:
        """计算Alpha Freshness — 新上榜股票得分高。"""
        freshness_map = {}
        for sym in symbols:
            streak = streak_map.get(sym, 0)
            if streak == 0:
                freshness_map[sym] = 1.0
            elif streak == 1:
                freshness_map[sym] = 0.5
            elif streak == 2:
                freshness_map[sym] = 0.3
            else:
                freshness_map[sym] = 0.0
        return freshness_map
