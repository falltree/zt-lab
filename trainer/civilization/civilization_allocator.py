"""Civilization Allocator - ACOS 2.1-7 四子引擎策略感知分配引擎。

4 Sub-Engines:
  1. NicheMatcher  — 识别当前生态位
  2. SpeciesSelector — 唤醒适配当前 Niche 的物种
  3. CapitalAllocator — 给不同文明分配话语权 (Dynamic = Base × Persistence × Reality)
  4. ConsensusEngine  — 形成文明共识

存储: storage/civilization/allocation_history.parquet, storage/civilization/memory.parquet
"""
import json
import polars as pl
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional
from datetime import date, datetime

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("civilization_allocator", "trainhub")

# ---------------------------------------------------------------------------
# Regime → Strategy base weight presets
# ACOS 2.1: 使用 Behavioral Regime 词汇表 (risk_on/risk_off/neutral/volatile/crisis)
# ---------------------------------------------------------------------------
REGIME_STRATEGY_WEIGHTS: dict[str, dict[str, float]] = {
    # Behavioral Regime (ACOS 2.1 — 物种行为反推市场)
    "risk_on":  {"Hunter": 0.55, "Citizen": 0.30, "Guardian": 0.15},
    "risk_off": {"Guardian": 0.60, "Citizen": 0.30, "Hunter": 0.10},
    "neutral":  {"Citizen": 0.45, "Guardian": 0.30, "Hunter": 0.25},
    "volatile": {"Guardian": 0.40, "Citizen": 0.35, "Hunter": 0.25},
    "crisis":   {"Guardian": 0.80, "Citizen": 0.20},
    # Legacy Regime (向后兼容)
    "bull":     {"Hunter": 0.50, "Citizen": 0.30, "Guardian": 0.20},
    "bear":     {"Guardian": 0.60, "Citizen": 0.30, "Hunter": 0.10},
    "range":    {"Citizen": 0.50, "Guardian": 0.30, "Hunter": 0.20},
    "panic":    {"Guardian": 0.80, "Citizen": 0.20},
    "euphoria": {"Hunter": 0.60, "Citizen": 0.30, "Guardian": 0.10},
}

# Behavioral Regime → Legacy Regime 映射 (用于Reality Library查询)
_REGIME_MAP: dict[str, str] = {
    "risk_on": "bull",
    "risk_off": "bear",
    "neutral": "range",
    "volatile": "range",
    "crisis": "panic",
}

# ---------------------------------------------------------------------------
# ACOS 2.1 Regime → (survival_weight, alpha_weight) 双目标适应度混合
# ---------------------------------------------------------------------------
REGIME_FITNESS_MIX: dict[str, tuple[float, float]] = {
    # Behavioral Regime
    "risk_on":  (0.3, 0.7),
    "risk_off": (0.8, 0.2),
    "neutral":  (0.5, 0.5),
    "volatile": (0.6, 0.4),
    "crisis":   (0.9, 0.1),
    # Legacy Regime
    "bull":     (0.3, 0.7),
    "euphoria": (0.2, 0.8),
    "range":    (0.5, 0.5),
    "bear":     (0.8, 0.2),
    "panic":    (0.9, 0.1),
}

# ---------------------------------------------------------------------------
# Thompson Sampling Beta priors per strategy
# ---------------------------------------------------------------------------
STRATEGY_PRIORS: dict[str, tuple[float, float]] = {
    "Guardian": (2.0, 1.0),
    "Hunter": (1.0, 2.0),
    "Citizen": (1.5, 1.5),
    "Explorer": (1.0, 1.0),
}

# ---------------------------------------------------------------------------
# AllocationResult dataclass
# ---------------------------------------------------------------------------
@dataclass
class AllocationResult:
    """分配结果。

    Attributes:
        species_weights: 物种ID → 权重映射。
        strategy_allocation: 策略 → 权重映射。
        extinction: 是否触发灭绝模式。
        market_regime: 当前市场状态。
        niche_signature: 当前生态位签名 (Regime|Theme|Style|Special)。
        persistence: {strategy: persistence_value}。
        reality_weights: {strategy: reality_weight}。
        confidence: 分配置信度 [0, 1]。
    """
    species_weights: dict = field(default_factory=dict)
    strategy_allocation: dict = field(default_factory=dict)
    extinction: bool = False
    market_regime: str = "range"
    niche_signature: str = ""
    persistence: dict = field(default_factory=dict)
    reality_weights: dict = field(default_factory=dict)
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# Allocation History Schema
# ---------------------------------------------------------------------------
ALLOCATION_SCHEMA = {
    "date": pl.Utf8,
    "market_regime": pl.Utf8,
    "niche_signature": pl.Utf8,
    "strategy_allocation": pl.Utf8,
    "species_weights": pl.Utf8,
    "persistence": pl.Utf8,
    "reality_weights": pl.Utf8,
    "extinction": pl.Boolean,
    "confidence": pl.Float64,
}

# ---------------------------------------------------------------------------
# Memory Schema
# ---------------------------------------------------------------------------
MEMORY_SCHEMA = {
    "date": pl.Utf8,
    "strategy": pl.Utf8,
    "alpha": pl.Float64,
    "beta": pl.Float64,
    "successes": pl.Float64,
    "failures": pl.Float64,
    "persistence": pl.Float64,
    "reality_weight": pl.Float64,
    "final_weight": pl.Float64,
}


# ===========================================================================
# Sub-Engine 1: NicheMatcher
# ===========================================================================
class NicheMatcher:
    """子引擎1: 识别当前生态位。

    使用 RealitySliceEngine 获取当前切片，构建 niche_signature。
    """

    @classmethod
    def match(cls, date_str: Optional[str] = None) -> dict:
        """Match current market to niche signature.

        ACOS 2.1-8: 优先使用 RealitySliceEngine（基于市场指标）判断 regime，
        BehavioralRegimeEngine 作为 fallback。

        RealitySliceEngine 基于趋势/宽度/波动率等市场指标，能准确反映当日市场状态；
        BehavioralRegimeEngine 基于物种行为反推，但物种行为数据不完整时几乎总返回crisis。

        Returns:
            {niche_signature, regime, theme, style, special}
        """
        regime = "neutral"
        theme = "mixed"
        style = "neutral"
        special = ""

        # 优先使用 RealitySliceEngine — 基于市场指标的regime判断
        reality_ok = False
        try:
            from trainer.reality.reality_slice_engine import RealitySliceEngine

            if date_str:
                slice_data = RealitySliceEngine.get_slice(date_str)
                if slice_data:
                    legacy_regime = slice_data.get("regime", "range")
                    regime = cls._legacy_to_behavioral(legacy_regime)
                    theme = slice_data.get("theme", "mixed")
                    style = slice_data.get("style", "neutral")
                    special = slice_data.get("special_flags", "")
                    reality_ok = True
                    logger.info(
                        f"NicheMatcher: reality regime={regime} (legacy={legacy_regime}), "
                        f"theme={theme}, style={style}"
                    )
        except Exception as e:
            logger.warning(f"NicheMatcher: RealitySliceEngine failed: {e}")

        # Fallback 1: BehavioralRegimeEngine（仅当RealitySliceEngine无数据时使用）
        if not reality_ok and date_str:
            try:
                from trainer.civilization.behavioral_regime import BehavioralRegimeEngine

                behavioral = BehavioralRegimeEngine.infer_regime(date_str)
                b_regime = behavioral.get("regime", "neutral")
                if b_regime != "neutral":
                    regime = b_regime
                    signals = behavioral.get("signals", {})
                    if signals.get("hunter_score", 0) > 0.5:
                        theme = "growth"
                        style = "aggressive"
                    elif signals.get("guardian_score", 0) > 0.5:
                        theme = "defensive"
                        style = "conservative"
                    elif signals.get("volume_score", 0) > 0.5:
                        theme = "volume_driven"
                        style = "volatile"
                    if b_regime == "crisis":
                        special = "mass_extinction"
                    logger.info(f"NicheMatcher: behavioral fallback regime={b_regime}")
            except Exception as e:
                logger.debug(f"NicheMatcher: BehavioralRegimeEngine fallback failed: {e}")

        # Fallback 2: market snapshot（仅当以上都失败时使用）
        if not reality_ok and regime == "neutral" and date_str:
            legacy_regime = cls._infer_regime_from_snapshot(date_str)
            if legacy_regime:
                regime = cls._legacy_to_behavioral(legacy_regime)

        niche_signature = f"{regime}|{theme}|{style}|{special}" if special else f"{regime}|{theme}|{style}"

        logger.info(
            f"NicheMatcher: signature={niche_signature}, "
            f"regime={regime}, theme={theme}, style={style}"
        )

        return {
            "niche_signature": niche_signature,
            "regime": regime,
            "theme": theme,
            "style": style,
            "special": special,
        }

    @classmethod
    def _legacy_to_behavioral(cls, legacy_regime: str) -> str:
        """将 legacy regime 词汇映射到 behavioral regime 词汇。"""
        mapping = {
            "bull": "risk_on",
            "euphoria": "risk_on",
            "bear": "risk_off",
            "panic": "crisis",
            "range": "neutral",
            "sideways": "neutral",
            "volatile": "volatile",
        }
        return mapping.get(legacy_regime, "neutral")

    @classmethod
    def _infer_regime_from_snapshot(cls, date_str: str) -> Optional[str]:
        """Fallback: 从 market snapshot 推断 regime。"""
        try:
            snapshot_path = (
                PathGuard.get_project_root()
                / "storage"
                / "market"
                / "market_snapshot_history.parquet"
            )
            if not PathGuard.exists(snapshot_path):
                return None

            snapshot = PathGuard.read_parquet(snapshot_path)
            if snapshot.is_empty():
                return None

            snapshot = snapshot.sort("date", descending=True)
            latest = snapshot.head(1)

            ret_60d = float(latest["market_return_60d"][0]) if "market_return_60d" in latest.columns else 0.0
            breadth = float(latest["market_breadth"][0]) if "market_breadth" in latest.columns else 0.5
            volatility = float(latest["market_volatility"][0]) if "market_volatility" in latest.columns else 0.01

            if volatility > 0.025 and breadth < 0.3:
                return "panic"
            if volatility > 0.025 and breadth > 0.7:
                return "euphoria"
            if ret_60d > 0.1 and breadth > 0.55:
                return "bull"
            if ret_60d < -0.1 and breadth < 0.45:
                return "bear"
            return "range"
        except Exception as e:
            logger.warning(f"NicheMatcher: snapshot fallback failed: {e}")
            return None


# ===========================================================================
# Sub-Engine 2: SpeciesSelector
# ===========================================================================
class SpeciesSelector:
    """子引擎2: 唤醒适配当前 Niche 的物种。

    根据当前 niche_signature，从 Species Registry 中选择适配的物种，
    并为每个物种计算 niche_match 分数。
    """

    # Strategy affinity to regime (ACOS 2.1: 使用 behavioral regime 词汇)
    # Hunter在crisis中也需要参与——临界事件（drift_up/synchronization）正是捕捉危机中反弹的机会
    STRATEGY_REGIME_AFFINITY: dict[str, set[str]] = {
        "Guardian": {"risk_off", "neutral", "crisis", "volatile", "bear", "range", "panic"},
        "Hunter": {"risk_on", "volatile", "bull", "euphoria", "crisis"},
        "Citizen": {"risk_on", "risk_off", "neutral", "bull", "bear", "range", "crisis"},
        "Explorer": {"neutral", "risk_on", "range", "euphoria", "crisis"},
    }

    @classmethod
    def select(cls, niche_signature: str, species_df: Optional[pl.DataFrame] = None) -> pl.DataFrame:
        """Select species that match the current niche.

        For each strategy type, select top species by niche_performance.
        Returns: selected species DataFrame with niche_match score.

        Args:
            niche_signature: e.g. "bull|single_dominant|growth|"
            species_df: Species Registry DataFrame. None → load from file.

        Returns:
            DataFrame with species_id, strategy_type, fitness, niche_match columns.
        """
        if species_df is None:
            species_df = cls._load_species_registry()

        if species_df is None or species_df.is_empty():
            logger.warning("SpeciesSelector: no species available")
            return pl.DataFrame(schema={
                "species_id": pl.Utf8,
                "strategy_type": pl.Utf8,
                "fitness": pl.Float64,
                "niche_match": pl.Float64,
            })

        # Map performance_score → fitness for internal use
        if "fitness" not in species_df.columns and "performance_score" in species_df.columns:
            species_df = species_df.with_columns(
                pl.col("performance_score").alias("fitness")
            )
        elif "fitness" not in species_df.columns:
            species_df = species_df.with_columns(pl.lit(0.0).alias("fitness"))

        # Parse niche signature
        parts = niche_signature.split("|")
        regime = parts[0] if len(parts) > 0 else "range"

        # Filter active species
        if "active" in species_df.columns:
            active = species_df.filter(pl.col("active"))
        else:
            active = species_df

        if active.is_empty():
            return pl.DataFrame(schema={
                "species_id": pl.Utf8,
                "strategy_type": pl.Utf8,
                "fitness": pl.Float64,
                "niche_match": pl.Float64,
            })

        # Compute niche_match score per species
        # 优先使用niche_performance（物种在特定regime下的实际表现），
        # 否则回退到strategy_type的regime亲和集
        niche_match_scores = []
        for row in active.iter_rows(named=True):
            strategy = row.get("strategy_type", "Citizen")

            # 尝试从niche_performance获取该regime下的实际表现
            niche_perf_str = row.get("niche_performance", "{}")
            niche_match = None
            if niche_perf_str and isinstance(niche_perf_str, str) and niche_perf_str not in ("", "{}"):
                try:
                    import json
                    niche_perf = json.loads(niche_perf_str)
                    if regime in niche_perf:
                        # niche_performance中该regime的fitness直接作为niche_match
                        niche_match = niche_perf[regime]
                except (json.JSONDecodeError, TypeError):
                    pass

            # 回退：从niche_signature匹配
            if niche_match is None:
                niche_sig = row.get("niche_signature", "")
                if niche_sig and "|" in niche_sig:
                    # niche_signature格式: "{regime}|{theme}|{style}|"
                    species_regime = niche_sig.split("|")[0]
                    if species_regime == regime:
                        niche_match = 0.8  # 精确匹配regime
                    elif species_regime != "unknown":
                        niche_match = 0.4  # 有niche但不匹配

            # 最终回退：strategy_type的regime亲和集
            if niche_match is None:
                affinity_regimes = cls.STRATEGY_REGIME_AFFINITY.get(strategy, set())
                niche_match = 1.0 if regime in affinity_regimes else 0.3

            niche_match_scores.append(niche_match)

        active = active.with_columns(pl.Series("niche_match", niche_match_scores))

        # Select top species per strategy type (max 5 per strategy)
        selected_frames = []
        for strategy in cls.STRATEGY_REGIME_AFFINITY:
            strategy_species = active.filter(pl.col("strategy_type") == strategy)
            if strategy_species.is_empty():
                continue
            # Sort by niche_match desc, then fitness desc
            strategy_species = strategy_species.sort(
                ["niche_match", "fitness"], descending=[True, True]
            )
            selected_frames.append(strategy_species.head(5))

        if not selected_frames:
            # Fallback: return all active sorted by fitness
            result = active.sort("fitness", descending=True).head(20)
        else:
            result = pl.concat(selected_frames)

        # Keep relevant columns
        keep_cols = [c for c in ["species_id", "strategy_type", "fitness", "niche_match"] if c in result.columns]
        result = result.select(keep_cols)

        logger.info(
            f"SpeciesSelector: selected {result.height} species "
            f"for niche={niche_signature}"
        )
        return result

    @classmethod
    def _load_species_registry(cls) -> Optional[pl.DataFrame]:
        """加载 Species Registry。"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Species registry not found: {path}")
            return None
        return PathGuard.read_parquet(path)


# ===========================================================================
# Sub-Engine 3: CapitalAllocator
# ===========================================================================
class CapitalAllocator:
    """子引擎3: 给不同文明分配话语权。

    Dynamic weight = Base × Persistence × Reality
    """

    @classmethod
    def allocate(cls, regime: str, date_str: Optional[str] = None) -> dict:
        """Allocate capital across strategies.

        Dynamic weight = Base × Persistence × Reality

        ACOS 2.1: Reality权重使用Regime自适应双目标适应度。

        Args:
            regime: Market regime (bull/bear/range/panic/euphoria).
            date_str: Date string for persistence computation.

        Returns:
            strategy_weights dict, e.g. {"Hunter": 0.45, "Citizen": 0.35, "Guardian": 0.20}
        """
        base_weights = REGIME_STRATEGY_WEIGHTS.get(regime, REGIME_STRATEGY_WEIGHTS["range"])

        dynamic_weights = {}
        for strategy, base_w in base_weights.items():
            persistence = cls.compute_persistence(regime, date_str)
            reality = cls.compute_reality_weight(strategy, regime=regime)
            dynamic_w = base_w * persistence * reality
            dynamic_weights[strategy] = dynamic_w

        # Normalize to sum to 1.0
        total = sum(dynamic_weights.values())
        if total > 0:
            dynamic_weights = {k: v / total for k, v in dynamic_weights.items()}

        logger.info(
            f"CapitalAllocator: regime={regime}, "
            f"base={base_weights}, dynamic={dynamic_weights}"
        )
        return dynamic_weights

    @classmethod
    def compute_persistence(cls, regime: str, date_str: Optional[str] = None, window: int = 10) -> float:
        """Compute regime persistence: how stable the market regime has been.

        Persistence = 1.0 - (regime变化频率)
        如果近N天regime一致，persistence高；如果频繁变化，persistence低。

        不再要求精确匹配某个regime名称，而是衡量regime稳定性。

        Args:
            regime: 当前regime (仅用于日志).
            date_str: End date for the window.
            window: Lookback window in days.

        Returns:
            Persistence value [0.0, 1.0].
        """
        try:
            from trainer.reality.reality_slice_engine import RealitySliceEngine

            library = RealitySliceEngine.load_library()
            if library.is_empty():
                return 1.0

            # Determine end date
            if date_str:
                if len(date_str) == 8 and date_str.isdigit():
                    date_str = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
                from datetime import date as date_type
                parts = date_str.split("-")
                end_date = date_type(int(parts[0]), int(parts[1]), int(parts[2]))
            else:
                end_date = library["date"].max()

            # Filter to last N days before end_date
            recent = library.filter(pl.col("date") <= end_date).sort("date", descending=True).head(window)

            if recent.is_empty():
                return 1.0

            # 计算regime稳定性: 最常见regime的出现比例
            regime_counts = recent["regime"].value_counts()
            if regime_counts.is_empty():
                return 1.0

            max_count = regime_counts["count"].max()
            persistence = max_count / recent.height

            return persistence

        except Exception as e:
            logger.warning(f"CapitalAllocator: persistence computation failed: {e}")
            return 1.0

    @classmethod
    def compute_reality_weight(cls, strategy_type: str, n_days: int = 20, regime: str = None) -> float:
        """Compute reality adjustment weight for a strategy.

        ACOS 2.1 UEG: Reality 权重只对 discovery 物种生效。
        engineered 物种使用固定权重 1.0 (中性), 需要先升级为 discovery 才能获得 Reality 反馈。

        连续映射替代三档硬编码，闭合 Reality 反馈:
        - effective_score ∈ [0, 1] → weight ∈ [0.5, 1.5]
        - weight = 0.5 + effective_score  (线性映射)

        Args:
            strategy_type: Strategy type (Guardian/Hunter/Citizen/Explorer).
            n_days: Lookback window (unused, kept for API compat).
            regime: 当前市场regime，用于双目标混合。

        Returns:
            Adjustment factor.
        """
        try:
            from trainer.reality.reality_engine import RealityEngine

            # 获取双目标适应度
            dual_scores = RealityEngine.get_dual_fitness_scores()

            # 加载物种注册表，找到该策略类型的物种
            path = PathGuard.get_species_path("species_registry.parquet")
            if not PathGuard.exists(path):
                return 1.0

            species_df = PathGuard.read_parquet(path)
            if species_df.is_empty():
                return 1.0

            if "strategy_type" not in species_df.columns:
                return 1.0

            strategy_species = species_df.filter(pl.col("strategy_type") == strategy_type)
            if strategy_species.is_empty():
                return 1.0

            # UEG: 分离 discovery 和 engineered 物种
            # 只有 discovery 物种参与 Reality 计算
            has_species_type = "species_type" in strategy_species.columns

            if has_species_type:
                discovery_species = strategy_species.filter(
                    pl.col("species_type") == "discovery"
                )
                if discovery_species.is_empty():
                    # 没有 discovery 物种 → 使用固定权重 1.0
                    logger.debug(
                        f"compute_reality_weight: no discovery species for "
                        f"{strategy_type}, using neutral weight 1.0"
                    )
                    return 1.0
                # 只用 discovery 物种计算
                strategy_species = discovery_species

            # 获取Regime的(survival_weight, alpha_weight)混合比例
            survival_w, alpha_w = REGIME_FITNESS_MIX.get(
                regime or "neutral", REGIME_FITNESS_MIX["neutral"]
            )

            # 计算该策略类型物种的Regime自适应有效分数
            effective_scores = []
            for sid in strategy_species["species_id"].to_list():
                if sid in dual_scores:
                    survival = dual_scores[sid].get("survival_score", 0.5)
                    alpha = dual_scores[sid].get("alpha_score", 0.5)
                    effective = survival_w * survival + alpha_w * alpha
                    effective_scores.append(effective)

            if not effective_scores:
                # 回退: 使用旧的reality_score逻辑
                all_scores = RealityEngine.get_all_reality_scores()
                scores = []
                for sid in strategy_species["species_id"].to_list():
                    if sid in all_scores:
                        scores.append(all_scores[sid])
                if not scores:
                    return 1.0
                avg_score = sum(scores) / len(scores)
            else:
                avg_score = sum(effective_scores) / len(effective_scores)

            # ACOS 2.1: 连续映射 [0,1] → [0.5, 1.5]
            # score=0 → 0.5 (减半), score=0.5 → 1.0 (中性), score=1.0 → 1.5 (加码50%)
            weight = 0.5 + avg_score
            return max(0.3, min(weight, 1.8))  # 安全边界

        except Exception as e:
            logger.warning(f"CapitalAllocator: reality weight computation failed: {e}")
            return 1.0


# ===========================================================================
# Sub-Engine 4: ConsensusEngine
# ===========================================================================
class ConsensusEngine:
    """子引擎4: 形成文明共识。

    Civilization Score = Σ[score_i × niche_match_i × persistence_i × reality_i] / Σ(weights)
    """

    @classmethod
    def consensus(
        cls,
        species_scores: dict,
        species_weights: dict,
    ) -> dict:
        """Compute civilization consensus score for each stock.

        Civilization Score = Σ[score_i × niche_match_i × persistence_i × reality_i] / Σ(weights)

        Args:
            species_scores: {species_id: {stock_code: score}}
            species_weights: {species_id: weight}

        Returns:
            {stock_code: civilization_score}
        """
        if not species_scores or not species_weights:
            return {}

        # Collect all stock codes
        all_stocks: set[str] = set()
        for sid, scores in species_scores.items():
            all_stocks.update(scores.keys())

        consensus_scores: dict[str, float] = {}
        for stock in all_stocks:
            weighted_sum = 0.0
            weight_sum = 0.0

            for sid, weight in species_weights.items():
                if sid not in species_scores:
                    continue
                stock_score = species_scores[sid].get(stock, 0.0)
                weighted_sum += stock_score * weight
                weight_sum += weight

            if weight_sum > 0:
                consensus_scores[stock] = weighted_sum / weight_sum
            else:
                consensus_scores[stock] = 0.0

        logger.info(
            f"ConsensusEngine: computed consensus for {len(consensus_scores)} stocks"
        )
        return consensus_scores


# ===========================================================================
# Main CivilizationAllocator
# ===========================================================================
class CivilizationAllocator:
    """ACOS 2.1-7 四子引擎策略感知分配引擎。

    Step 1: NicheMatcher.match() → current niche
    Step 2: SpeciesSelector.select() → matched species
    Step 3: CapitalAllocator.allocate() → strategy weights
    Step 4: ConsensusEngine.consensus() → final weights
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def allocate(cls, date_str: Optional[str] = None) -> AllocationResult:
        """主分配方法。使用4个子引擎计算物种权重分配。

        Args:
            date_str: 日期字符串，用于推断市场状态和记录分配。

        Returns:
            AllocationResult 分配结果。
        """
        logger.info("Allocating species weights via 4 sub-engines ...")

        # Step 1: NicheMatcher → current niche
        niche = NicheMatcher.match(date_str)
        regime = niche["regime"]
        niche_signature = niche["niche_signature"]

        logger.info(f"Step 1 NicheMatcher: regime={regime}, niche={niche_signature}")

        # Step 2: SpeciesSelector → matched species
        species_df = cls._load_species_registry()
        if species_df is None or species_df.is_empty():
            logger.warning("No species available for allocation")
            return AllocationResult(
                market_regime=regime,
                niche_signature=niche_signature,
                extinction=True,
                confidence=0.0,
            )

        selected = SpeciesSelector.select(niche_signature, species_df)
        if selected.is_empty():
            logger.warning("SpeciesSelector returned empty selection")
            return AllocationResult(
                market_regime=regime,
                niche_signature=niche_signature,
                extinction=True,
                confidence=0.0,
            )

        logger.info(f"Step 2 SpeciesSelector: {selected.height} species selected")

        # Step 3: CapitalAllocator → strategy weights (Base × Persistence × Reality)
        extinction = cls.detect_extinction(species_df, regime)
        if extinction:
            logger.warning("Extinction detected! All species deactivated.")
            result = AllocationResult(
                extinction=True,
                market_regime=regime,
                niche_signature=niche_signature,
                confidence=0.0,
            )
            cls.save_allocation(result, date_str)
            return result

        strategy_weights = CapitalAllocator.allocate(regime, date_str)

        # Compute persistence and reality per strategy
        persistence_map = {}
        reality_map = {}
        for strategy in strategy_weights:
            persistence_map[strategy] = CapitalAllocator.compute_persistence(regime, date_str)
            reality_map[strategy] = CapitalAllocator.compute_reality_weight(strategy, regime=regime)

        logger.info(
            f"Step 3 CapitalAllocator: strategies={strategy_weights}, "
            f"persistence={persistence_map}, reality={reality_map}"
        )

        # Step 4: Allocate species within each strategy
        species_weights = cls._allocate_by_strategy(selected, strategy_weights)

        # Compute confidence
        confidence = cls._compute_confidence(selected, strategy_weights)

        result = AllocationResult(
            species_weights=species_weights,
            strategy_allocation=strategy_weights,
            extinction=False,
            market_regime=regime,
            niche_signature=niche_signature,
            persistence=persistence_map,
            reality_weights=reality_map,
            confidence=confidence,
        )

        logger.info(
            f"Allocation result: regime={regime}, niche={niche_signature}, "
            f"strategies={strategy_weights}, "
            f"species_count={len(species_weights)}, "
            f"confidence={confidence:.3f}"
        )

        # Save allocation
        cls.save_allocation(result, date_str)

        # Update memory
        cls._update_memory(strategy_weights, regime, date_str, persistence_map, reality_map)

        return result

    @classmethod
    def detect_extinction(cls, species_df: pl.DataFrame, market_regime: str) -> bool:
        """检测是否触发灭绝模式。

        灭绝条件:
        - Panic 模式下所有物种 fitness 极低
        - 活跃物种数量为 0

        Args:
            species_df: Species Registry。
            market_regime: 当前市场状态。

        Returns:
            是否触发灭绝。
        """
        if species_df.is_empty():
            return True

        # Check active species
        if "active" in species_df.columns:
            active = species_df.filter(pl.col("active"))
            if active.is_empty():
                return True

        # In panic mode, check if any species can survive
        if market_regime == "panic":
            score_col = "performance_score" if "performance_score" in species_df.columns else "fitness"
            if score_col in species_df.columns:
                max_score = float(species_df[score_col].max())
                if max_score < 0.05:
                    logger.warning(f"Panic regime + max_score={max_score:.4f} → extinction")
                    return True

        return False

    @classmethod
    def save_allocation(cls, result: AllocationResult, date_str: Optional[str] = None) -> None:
        """保存分配结果到历史记录。

        Args:
            result: 分配结果。
            date_str: 日期字符串。
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        row = pl.DataFrame([{
            "date": date_str,
            "market_regime": result.market_regime,
            "niche_signature": result.niche_signature,
            "strategy_allocation": json.dumps(result.strategy_allocation),
            "species_weights": json.dumps(result.species_weights),
            "persistence": json.dumps(result.persistence),
            "reality_weights": json.dumps(result.reality_weights),
            "extinction": result.extinction,
            "confidence": result.confidence,
        }])

        path = PathGuard.get_civilization_path("allocation_history.parquet")

        if PathGuard.exists(path):
            existing = PathGuard.read_parquet(path)
            # Ensure schema compatibility: add missing columns
            for col in row.columns:
                if col not in existing.columns:
                    existing = existing.with_columns(pl.lit(None).cast(row[col].dtype).alias(col))
            for col in existing.columns:
                if col not in row.columns:
                    row = row.with_columns(pl.lit(None).cast(existing[col].dtype).alias(col))
            combined = pl.concat([existing, row])
            PathGuard.write_parquet(combined, path)
        else:
            PathGuard.write_parquet(row, path)

        logger.info(f"Allocation saved for {date_str}")

    @classmethod
    def load_allocation(cls, date_str: str) -> Optional[AllocationResult]:
        """加载指定日期的分配结果。

        Args:
            date_str: 日期字符串。

        Returns:
            AllocationResult 或 None。
        """
        path = PathGuard.get_civilization_path("allocation_history.parquet")
        if not PathGuard.exists(path):
            return None

        history = PathGuard.read_parquet(path)
        row = history.filter(pl.col("date") == date_str)

        if row.is_empty():
            return None

        row = row.head(1)

        try:
            strategy_allocation = json.loads(row["strategy_allocation"][0])
        except (json.JSONDecodeError, IndexError):
            strategy_allocation = {}

        try:
            species_weights = json.loads(row["species_weights"][0])
        except (json.JSONDecodeError, IndexError):
            species_weights = {}

        try:
            persistence = json.loads(row["persistence"][0])
        except (json.JSONDecodeError, IndexError, KeyError):
            persistence = {}

        try:
            reality_weights = json.loads(row["reality_weights"][0])
        except (json.JSONDecodeError, IndexError, KeyError):
            reality_weights = {}

        niche_signature = ""
        if "niche_signature" in row.columns:
            niche_signature = str(row["niche_signature"][0])

        return AllocationResult(
            species_weights=species_weights,
            strategy_allocation=strategy_allocation,
            extinction=bool(row["extinction"][0]),
            market_regime=str(row["market_regime"][0]),
            niche_signature=niche_signature,
            persistence=persistence,
            reality_weights=reality_weights,
            confidence=float(row["confidence"][0]),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_species_registry(cls) -> Optional[pl.DataFrame]:
        """加载 Species Registry。"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Species registry not found: {path}")
            return None
        return PathGuard.read_parquet(path)

    # 同族物种相似度阈值 — 余弦相似度超过此值视为同质，需合并
    SPECIES_SIMILARITY_THRESHOLD = 0.95

    @classmethod
    def _allocate_by_strategy(
        cls,
        species_df: pl.DataFrame,
        strategy_weights: dict,
    ) -> dict:
        """在策略内部分配物种权重。

        ACOS 2.1: 同族高相似度物种合并为物种组，按组贡献。
        同族物种如果因子权重余弦相似度 > SPECIES_SIMILARITY_THRESHOLD，
        只保留得分最高的一个代表，避免同质物种稀释权重。

        Args:
            species_df: Selected species DataFrame (must have species_id, strategy_type, fitness).
            strategy_weights: 策略 → 权重映射。

        Returns:
            物种ID → 权重映射。
        """
        # Step 1: 去重 — 同族高相似度物种只保留最优代表
        species_df = cls._deduplicate_similar_species(species_df)

        species_weights = {}

        for strategy, budget in strategy_weights.items():
            # Find species belonging to this strategy
            if "strategy_type" in species_df.columns:
                strategy_species = species_df.filter(pl.col("strategy_type") == strategy)
            else:
                strategy_species = species_df

            if strategy_species.is_empty():
                continue

            # Sort by score descending
            # ACOS 2.1: 优先使用 reality_score (Reality反馈闭环)
            score_col = "reality_score" if "reality_score" in strategy_species.columns else (
                "performance_score" if "performance_score" in strategy_species.columns else "fitness"
            )
            if score_col in strategy_species.columns:
                strategy_species = strategy_species.sort(score_col, descending=True)

            # Take top species (max 5 per strategy)
            top = strategy_species.head(5)

            # Distribute budget proportionally by score
            if score_col in top.columns:
                score_values = top[score_col].to_list()
                total_score = sum(score_values)
                if total_score > 0:
                    for row in top.iter_rows(named=True):
                        sid = row["species_id"]
                        weight = budget * (row[score_col] / total_score)
                        species_weights[sid] = weight
                else:
                    equal_weight = budget / top.height
                    for row in top.iter_rows(named=True):
                        species_weights[row["species_id"]] = equal_weight
            else:
                equal_weight = budget / top.height
                for row in top.iter_rows(named=True):
                    species_weights[row["species_id"]] = equal_weight

        # Normalize to sum to 1.0
        total = sum(species_weights.values())
        if total > 0:
            species_weights = {k: v / total for k, v in species_weights.items()}

        return species_weights

    @classmethod
    def _deduplicate_similar_species(cls, species_df: pl.DataFrame) -> pl.DataFrame:
        """去重同族高相似度物种，每组只保留得分最高的代表。

        使用因子权重余弦相似度衡量物种间相似性。
        同族（同semantic_label）物种相似度 > SPECIES_SIMILARITY_THRESHOLD 时合并。

        Args:
            species_df: 物种DataFrame

        Returns:
            去重后的DataFrame
        """
        if species_df.is_empty() or species_df.height <= 1:
            return species_df

        # 提取每个物种的因子权重
        species_weights_map = {}
        for row in species_df.iter_rows(named=True):
            sid = row["species_id"]
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                fw = vit.get("factor_weights", {})
                if fw:
                    species_weights_map[sid] = fw
            except (json.JSONDecodeError, TypeError):
                pass

        if not species_weights_map:
            return species_df

        # 按家族分组
        family_groups = {}
        for row in species_df.iter_rows(named=True):
            sid = row["species_id"]
            vit_str = row.get("vitality_distribution", "{}")
            try:
                vit = json.loads(vit_str) if isinstance(vit_str, str) else vit_str
                family = vit.get("family", row.get("semantic_label", "unknown"))
            except (json.JSONDecodeError, TypeError):
                family = row.get("semantic_label", "unknown")
            if family not in family_groups:
                family_groups[family] = []
            family_groups[family].append(sid)

        # 对每个家族内的物种做相似度去重
        removed_ids = set()
        for family, members in family_groups.items():
            if len(members) <= 1:
                continue

            # 计算两两相似度，标记需要移除的
            for i in range(len(members)):
                if members[i] in removed_ids:
                    continue
                for j in range(i + 1, len(members)):
                    if members[j] in removed_ids:
                        continue
                    w1 = species_weights_map.get(members[i], {})
                    w2 = species_weights_map.get(members[j], {})
                    if not w1 or not w2:
                        continue
                    similarity = cls._cosine_similarity(w1, w2)
                    if similarity > cls.SPECIES_SIMILARITY_THRESHOLD:
                        # 保留得分更高的，移除得分更低的
                        row_i = species_df.filter(pl.col("species_id") == members[i])
                        row_j = species_df.filter(pl.col("species_id") == members[j])
                        score_i = float(row_i["reality_score"][0]) if "reality_score" in row_i.columns and row_i.height > 0 else 0.0
                        score_j = float(row_j["reality_score"][0]) if "reality_score" in row_j.columns and row_j.height > 0 else 0.0
                        if score_i >= score_j:
                            removed_ids.add(members[j])
                        else:
                            removed_ids.add(members[i])

        if removed_ids:
            result = species_df.filter(~pl.col("species_id").is_in(list(removed_ids)))
            logger.info(
                f"_deduplicate_similar_species: removed {len(removed_ids)} duplicate species "
                f"(similarity > {cls.SPECIES_SIMILARITY_THRESHOLD}), "
                f"kept {result.height}/{species_df.height}"
            )
            return result

        return species_df

    @staticmethod
    def _cosine_similarity(w1: dict, w2: dict) -> float:
        """计算两个权重字典的余弦相似度"""
        import math
        all_keys = set(w1.keys()) | set(w2.keys())
        if not all_keys:
            return 1.0
        dot = sum(w1.get(k, 0) * w2.get(k, 0) for k in all_keys)
        norm1 = math.sqrt(sum(v ** 2 for v in w1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in w2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    @classmethod
    def _compute_confidence(cls, species_df: pl.DataFrame, strategy_weights: dict) -> float:
        """计算分配置信度。

        置信度基于:
        - 物种数量 (更多 = 更高)
        - 策略覆盖度 (更多策略 = 更高)
        - 平均 fitness (更高 = 更高)

        Args:
            species_df: Selected species DataFrame。
            strategy_weights: 策略权重。

        Returns:
            置信度 [0, 1]。
        """
        confidence = 0.0

        # Species count factor (0-0.3)
        n_species = species_df.height
        species_factor = min(n_species / 20.0, 1.0) * 0.3

        # Strategy coverage factor (0-0.3)
        n_strategies = len(strategy_weights)
        strategy_factor = min(n_strategies / 4.0, 1.0) * 0.3

        # Score factor (0-0.4)
        score_col = "performance_score" if "performance_score" in species_df.columns else "fitness"
        if score_col in species_df.columns and not species_df.is_empty():
            avg_score = float(species_df[score_col].mean())
            score_factor = min(avg_score, 1.0) * 0.4
        else:
            score_factor = 0.0

        confidence = species_factor + strategy_factor + score_factor
        return min(confidence, 1.0)

    @classmethod
    def _update_memory(
        cls,
        strategy_weights: dict,
        market_regime: str,
        date_str: Optional[str] = None,
        persistence_map: Optional[dict] = None,
        reality_map: Optional[dict] = None,
    ) -> None:
        """更新分配记忆。

        Args:
            strategy_weights: 当前策略权重。
            market_regime: 当前市场状态。
            date_str: 日期字符串。
            persistence_map: {strategy: persistence_value}。
            reality_map: {strategy: reality_weight}。
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        if persistence_map is None:
            persistence_map = {}
        if reality_map is None:
            reality_map = {}

        memory = cls._load_memory()

        rows = []
        for strategy, weight in strategy_weights.items():
            alpha, beta_param = STRATEGY_PRIORS.get(strategy, (1.0, 1.0))

            # Update: if weight is high, increase alpha (success); otherwise increase beta (failure)
            if weight > 0.3:
                alpha += 0.1
            else:
                beta_param += 0.1

            persistence = persistence_map.get(strategy, 1.0)
            reality = reality_map.get(strategy, 1.0)
            final_weight = weight * persistence * reality

            rows.append({
                "date": date_str,
                "strategy": strategy,
                "alpha": alpha,
                "beta": beta_param,
                "successes": weight,
                "failures": 1.0 - weight,
                "persistence": persistence,
                "reality_weight": reality,
                "final_weight": final_weight,
            })

        new_memory = pl.DataFrame(rows, schema=MEMORY_SCHEMA)

        if memory.is_empty():
            combined = new_memory
        else:
            # Ensure schema compatibility
            for col in new_memory.columns:
                if col not in memory.columns:
                    memory = memory.with_columns(pl.lit(None).cast(new_memory[col].dtype).alias(col))
            for col in memory.columns:
                if col not in new_memory.columns:
                    new_memory = new_memory.with_columns(pl.lit(None).cast(memory[col].dtype).alias(col))
            combined = pl.concat([memory, new_memory])

        # Keep only last 100 records per strategy
        if "strategy" in combined.columns and combined.height > 400:
            combined = (
                combined.sort("date", descending=True)
                .group_by("strategy")
                .map_groups(lambda g: g.head(100))
            )

        path = PathGuard.get_civilization_path("memory.parquet")
        PathGuard.write_parquet(combined, path)

    @classmethod
    def _load_memory(cls) -> pl.DataFrame:
        """加载分配记忆。

        Returns:
            记忆 DataFrame。
        """
        path = PathGuard.get_civilization_path("memory.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=MEMORY_SCHEMA)
        return PathGuard.read_parquet(path)
