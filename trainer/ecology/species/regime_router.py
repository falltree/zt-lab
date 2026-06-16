"""Civilization Router - 市场风险偏好驱动的文明路由器。

从RegimeRouter升级而来，核心区别:
- RegimeRouter: 固定Core 60% + Hunter 40%，只调整物种权重
- CivilizationRouter: 根据RiskAppetite动态切换文明主导权

路由层级:
1. Risk Appetite → 决定Core/Hunter文明分配比例
2. Regime → 决定每层内物种权重
3. Performance Hints → 微调物种权重（±30%）

risk_on:  Hunter主导 (最高70%)
neutral:  Core主导 (60%)
risk_off: Core绝对主导 (最高85%)
"""
import numpy as np
from typing import Dict, List, Optional
from core.logger import Logger
from trainer.ecology.species.species_config import SpeciesConfig, SPECIES_REGISTRY, get_core_species, get_hunter_species
from trainer.ecology.species.species_archive import SpeciesArchive
from trainer.ecology.species.risk_appetite import RiskAppetiteEngine
from trainer.ecology.stress.regime_map import RegimeMap

logger = Logger.get_logger("civilization_router", "trainhub")

THEME_SPECIES_AFFINITY = {
    "AI": {"trend_follower": 1.2, "momentum_rider": 1.5, "momentum_breakout": 1.4, "sentiment_chaser": 1.2},
    "robot": {"trend_follower": 1.1, "momentum_rider": 1.3, "momentum_breakout": 1.3},
    "computing": {"trend_follower": 1.1, "momentum_rider": 1.3, "momentum_breakout": 1.2},
    "military": {"trend_follower": 1.1, "momentum_breakout": 1.2, "defensive": 1.1},
    "gold": {"defensive": 1.4, "crisis_survivor": 1.3, "mean_reverter": 1.1},
    "consumer": {"defensive": 1.2, "mean_reverter": 1.1},
    "new_energy": {"trend_follower": 1.1, "momentum_rider": 1.2, "volatility_harvester": 1.1},
    "biotech": {"mean_reverter": 1.2, "sentiment_chaser": 1.2, "volatility_harvester": 1.1},
    "semiconductor": {"trend_follower": 1.2, "momentum_rider": 1.4, "momentum_breakout": 1.3},
    "finance": {"defensive": 1.2, "crisis_survivor": 1.1, "mean_reverter": 1.1},
}


class CivilizationRouter:
    """文明路由器 - 市场风险偏好驱动的双层文明切换"""

    DEFAULT_CORE_ALLOCATION = 0.60
    DEFAULT_HUNTER_ALLOCATION = 0.40

    @classmethod
    def route(cls, current_regime: str = None,
              regime_map: Dict[str, str] = None,
              date_str: str = None,
              cs_df=None,
              performance_hints: Dict[str, float] = None,
              risk_appetite: str = None,
              risk_confidence: float = None,
              hot_themes: List[Dict] = None) -> Dict[str, float]:
        """根据市场风险偏好+regime分配物种权重。

        Args:
            current_regime: 直接指定当前regime
            regime_map: {date_str: regime} 映射
            date_str: 从regime_map查找的日期
            cs_df: 当日CS截面数据（用于RiskAppetite计算）
            performance_hints: {species_id: recent_sharpe}
            risk_appetite: 直接指定风险偏好（跳过计算）
            risk_confidence: 直接指定置信度
            hot_themes: [{theme: str, momentum: float}] 当前热门主题

        Returns:
            {species_id: allocation_weight} 权重和=1.0
        """
        if current_regime is None:
            if regime_map and date_str:
                current_regime = regime_map.get(date_str, "sideways")
            else:
                current_regime = cls._detect_current_regime()

        core_budget, hunter_budget = cls._compute_civilization_budget(
            cs_df, current_regime, risk_appetite, risk_confidence
        )

        return cls._dual_layer_route(current_regime, core_budget, hunter_budget,
                                      performance_hints, hot_themes)

    @classmethod
    def _compute_civilization_budget(cls, cs_df, regime: str,
                                      risk_appetite: str = None,
                                      risk_confidence: float = None,
                                      risk_vector: Dict[str, float] = None) -> tuple:
        """计算文明预算分配。

        优先级:
        1. RS矩阵风险向量 → sigmoid连续分配（质变级）
        2. risk_appetite + confidence → 离散3态分配
        3. cs_df推断 → 个股统计推断
        4. regime默认 → 固定分配

        sigmoid连续分配:
        hunter_weight = sigmoid(smallcap + growth + tech - defensive)
        """
        if risk_vector and len(risk_vector) >= 3:
            return cls._sigmoid_allocation(risk_vector)

        if risk_appetite is not None and risk_confidence is not None:
            alloc = RiskAppetiteEngine._compute_civilization_allocation(
                risk_appetite, risk_confidence
            )
            return alloc["core_weight"], alloc["hunter_weight"]

        if cs_df is not None and not (hasattr(cs_df, 'is_empty') and cs_df.is_empty()):
            assessment = RiskAppetiteEngine.assess(cs_df, regime=regime)
            alloc = assessment["civilization_allocation"]
            rv = assessment.get("risk_vector")
            if rv and len(rv) >= 3:
                return cls._sigmoid_allocation(rv)
            appetite = assessment["risk_appetite"]
            confidence = assessment["confidence"]
            logger.debug(f"Risk appetite: {appetite} (confidence={confidence:.2f}) "
                         f"→ Core={alloc['core_weight']:.0%} Hunter={alloc['hunter_weight']:.0%}")
            return alloc["core_weight"], alloc["hunter_weight"]

        base = {
            "bull": (0.45, 0.55),
            "bear": (0.80, 0.20),
            "volatile": (0.50, 0.50),
            "sideways": (0.65, 0.35),
        }
        return base.get(regime, (cls.DEFAULT_CORE_ALLOCATION, cls.DEFAULT_HUNTER_ALLOCATION))

    @classmethod
    def _sigmoid_allocation(cls, risk_vector: Dict[str, float]) -> tuple:
        """sigmoid连续分配 — 基于RS矩阵风险向量。

        hunter_weight = sigmoid(
            smallcap_strength * 0.25
          + growth_strength * 0.20
          + tech_strength * 0.20
          + microcap_mania * 0.15
          + ai_cycle * 0.10
          - defensive_strength * 0.15
          + resource_cycle * 0.05
        )

        sigmoid输出范围 [0.10, 0.90]:
        - 全部负信号 → hunter=10%（熊市）
        - 中性 → hunter=35%
        - 科技主升浪 → hunter=80%
        - 微盘狂热 → hunter=90%
        """
        smallcap = risk_vector.get("smallcap_strength", 0.0)
        growth = risk_vector.get("growth_strength", 0.0)
        tech = risk_vector.get("tech_strength", 0.0)
        defensive = risk_vector.get("defensive_strength", 0.0)
        resource = risk_vector.get("resource_cycle", 0.0)
        microcap = risk_vector.get("microcap_mania", 0.0)
        ai = risk_vector.get("ai_cycle", 0.0)

        x = (
            smallcap * 0.25
            + growth * 0.20
            + tech * 0.20
            + microcap * 0.15
            + ai * 0.10
            - defensive * 0.15
            + resource * 0.05
        )

        sigmoid_val = 1.0 / (1.0 + np.exp(-x * 2.0))

        hunter_weight = 0.10 + sigmoid_val * 0.80
        hunter_weight = float(np.clip(hunter_weight, 0.10, 0.90))
        core_weight = 1.0 - hunter_weight

        logger.debug(f"Sigmoid allocation: x={x:.3f} → "
                     f"Core={core_weight:.0%} Hunter={hunter_weight:.0%}")

        return core_weight, hunter_weight

    @classmethod
    def _dual_layer_route(cls, regime: str,
                           core_budget: float,
                           hunter_budget: float,
                           performance_hints: Dict[str, float] = None,
                           hot_themes: List[Dict] = None) -> Dict[str, float]:
        """双层路由：根据文明预算分配物种权重。"""
        active_champions = SpeciesArchive.load_all_champions()

        core_allocs = cls._compute_layer_allocations(regime, "core")
        hunter_allocs = cls._compute_layer_allocations(regime, "hunter")

        core_filtered = {sid: w for sid, w in core_allocs.items() if sid in active_champions}
        hunter_filtered = {sid: w for sid, w in hunter_allocs.items() if sid in active_champions}

        if not core_filtered and not hunter_filtered:
            logger.warning("No active species champions, using equal weight")
            available = list(SPECIES_REGISTRY.keys())
            return {sid: 1.0 / len(available) for sid in available}

        if performance_hints:
            core_filtered = cls._apply_performance_adjustment(core_filtered, performance_hints)
            hunter_filtered = cls._apply_performance_adjustment(hunter_filtered, performance_hints)

        core_filtered = cls._apply_theme_overlay(core_filtered, hot_themes)
        hunter_filtered = cls._apply_theme_overlay(hunter_filtered, hot_themes)

        core_total = sum(core_filtered.values()) or 1.0
        hunter_total = sum(hunter_filtered.values()) or 1.0

        core_normalized = {sid: w / core_total for sid, w in core_filtered.items()}
        hunter_normalized = {sid: w / hunter_total for sid, w in hunter_filtered.items()}

        has_core = len(core_filtered) > 0
        has_hunter = len(hunter_filtered) > 0

        if has_core and has_hunter:
            pass
        elif has_core:
            core_budget = 1.0
            hunter_budget = 0.0
        else:
            core_budget = 0.0
            hunter_budget = 1.0

        result = {}
        for sid, w in core_normalized.items():
            result[sid] = w * core_budget
        for sid, w in hunter_normalized.items():
            result[sid] = w * hunter_budget

        return result

    MIN_REGIME_AFFINITY = 0.2

    @classmethod
    def _compute_layer_allocations(cls, regime: str, layer: str) -> Dict[str, float]:
        """计算指定层的物种权重。

        所有物种在所有regime下都有最低权重(MIN_REGIME_AFFINITY)，
        确保不会因为regime不匹配而完全关闭某个物种。
        """
        if layer == "core":
            layer_species = get_core_species()
        else:
            layer_species = get_hunter_species()

        raw_weights = {}
        for species_id, config in layer_species.items():
            affinity = config.regime_affinity.get(regime, 0.0)
            raw_weights[species_id] = max(affinity, cls.MIN_REGIME_AFFINITY)

        total = sum(raw_weights.values())
        return {sid: w / total for sid, w in raw_weights.items()}

    @classmethod
    def _apply_performance_adjustment(cls, weights: Dict[str, float],
                                       performance_hints: Dict[str, float]) -> Dict[str, float]:
        """根据近期IC/Sharpe表现微调物种权重。"""
        adjusted = {}
        for sid, base_weight in weights.items():
            perf = performance_hints.get(sid, 0.0)
            if perf > 0:
                boost = min(0.30, perf * 0.10)
            elif perf < 0:
                boost = max(-0.30, perf * 0.10)
            else:
                boost = 0.0
            adjusted[sid] = max(0.05, base_weight * (1.0 + boost))

        return adjusted

    @classmethod
    def _apply_theme_overlay(cls, weights: Dict[str, float],
                              hot_themes: List[Dict] = None) -> Dict[str, float]:
        """P2: Theme Civilization — 主题物种权重覆盖层。

        当AI主题强势时，AI相关物种(momentum_rider, momentum_breakout)权重提升。
        当防御主题强势时，防御物种(defensive, crisis_survivor)权重提升。

        公式: weight *= 1.0 + strength * (affinity - 1.0) * 0.5
        - strength = min(1.0, max(0.0, momentum * 2.0))  (仅正动量触发)
        - affinity = THEME_SPECIES_AFFINITY[theme][species]
        """
        if not hot_themes:
            try:
                from engines.ecology.theme_engine import ThemeEngine
                hot_themes = ThemeEngine.get_hot_themes(3)
            except Exception:
                return weights

        if not hot_themes:
            return weights

        adjusted = dict(weights)

        for theme_info in hot_themes:
            theme_name = theme_info.get("theme", "")
            momentum = theme_info.get("momentum", 0.0)

            if momentum <= 0:
                continue

            affinity = THEME_SPECIES_AFFINITY.get(theme_name, {})
            if not affinity:
                continue

            strength = min(1.0, momentum * 2.0)

            for species_id, boost in affinity.items():
                if species_id in adjusted:
                    adjusted[species_id] *= (1.0 + strength * (boost - 1.0) * 0.5)

        return adjusted

    @classmethod
    def _detect_current_regime(cls) -> str:
        """检测当前市场regime。"""
        regime_map = RegimeMap.load()
        if not regime_map:
            return "sideways"

        latest_date = max(regime_map.keys())
        return regime_map.get(latest_date, "sideways")

    @classmethod
    def route_history(cls, regime_map: Dict[str, str],
                      cs_df=None,
                      performance_history: Dict[str, Dict[str, float]] = None,
                      risk_appetite_history: Dict[str, Dict] = None,
                      theme_history: Dict[str, List[Dict]] = None) -> Dict[str, Dict[str, float]]:
        """为历史每一天生成物种权重（文明路由）。

        Args:
            regime_map: {date_str: regime}
            cs_df: CS数据（用于计算风险偏好）
            performance_history: {date_str: {species_id: sharpe}}
            risk_appetite_history: {date_str: risk_appetite_assessment}
            theme_history: {date_str: [{theme, momentum}]} 主题强度历史
        """
        if risk_appetite_history is None and cs_df is not None:
            risk_appetite_history = RiskAppetiteEngine.assess_history(cs_df, regime_map)

        result = {}
        for date_str, regime in regime_map.items():
            perf_hints = None
            if performance_history and date_str in performance_history:
                perf_hints = performance_history[date_str]

            risk_appetite = None
            risk_confidence = None
            if risk_appetite_history and date_str in risk_appetite_history:
                ra = risk_appetite_history[date_str]
                risk_appetite = ra.get("risk_appetite")
                risk_confidence = ra.get("confidence", 0.0)

            hot_themes = None
            if theme_history and date_str in theme_history:
                hot_themes = theme_history[date_str]

            result[date_str] = cls._dual_layer_route(
                regime,
                *cls._compute_civilization_budget(
                    None, regime, risk_appetite, risk_confidence
                ),
                performance_hints=perf_hints,
                hot_themes=hot_themes,
            )

        return result

    @classmethod
    def compute_performance_hints(cls, cs_df, label_df, regime_map: Dict[str, str],
                                   window: int = 20) -> Dict[str, Dict[str, float]]:
        """计算每个日期的物种近期表现提示。"""
        import polars as pl
        from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay

        champions = SpeciesArchive.load_all_champions()
        if not champions:
            return {}

        dates = sorted(cs_df["date"].unique().to_list())
        if len(dates) < window:
            return {}

        species_daily_ic = {sid: [] for sid in champions}
        date_ic_map = {}

        for date in dates:
            date_str = str(date)
            day_cs = cs_df.filter(pl.col("date") == date)
            if day_cs.is_empty():
                continue

            next_dates = [d for d in dates if d > date]
            if not next_dates:
                continue
            next_date = next_dates[0]
            next_label = label_df.filter(pl.col("date") == next_date) if label_df is not None else None
            if next_label is None or next_label.is_empty():
                continue

            label_col = "excess_return_1d" if "excess_return_1d" in next_label.columns else "future_return_1d"
            day_ics = {}

            for sid, genome in champions.items():
                factor_weights = PortfolioReplay._build_factor_weights(genome, day_cs.columns)
                if not factor_weights:
                    day_ics[sid] = 0.0
                    continue
                scored = PortfolioReplay._apply_alpha_score(day_cs, factor_weights, genome.cs_genome.rank_method)
                merged = scored.select(["symbol", "alpha_score"]).join(
                    next_label.select(["symbol", label_col]),
                    on="symbol", how="inner"
                )
                if merged.height < 30:
                    day_ics[sid] = 0.0
                    continue

                from scipy import stats as sp_stats
                scores = merged["alpha_score"].to_list()
                rets = merged[label_col].to_list()
                valid = [(s, r) for s, r in zip(scores, rets)
                         if s is not None and r is not None
                         and not (isinstance(r, float) and (r != r))]
                if len(valid) < 30:
                    day_ics[sid] = 0.0
                    continue

                s_arr, r_arr = zip(*valid)
                ic_val = float(sp_stats.spearmanr(list(s_arr), list(r_arr))[0])
                day_ics[sid] = ic_val if not np.isnan(ic_val) else 0.0

            date_ic_map[date_str] = day_ics

        sorted_dates = sorted(date_ic_map.keys())
        result = {}
        for i, date_str in enumerate(sorted_dates):
            start_idx = max(0, i - window + 1)
            window_dates = sorted_dates[start_idx:i+1]
            hints = {}
            for sid in champions:
                ics = [date_ic_map[d].get(sid, 0.0) for d in window_dates]
                mean_ic = float(np.mean(ics)) if ics else 0.0
                std_ic = float(np.std(ics)) if len(ics) > 1 else 1.0
                hints[sid] = mean_ic / (std_ic + 1e-8) * np.sqrt(252) if std_ic > 0 else 0.0
            result[date_str] = hints

        return result

    @classmethod
    def get_regime_summary(cls) -> Dict[str, Dict]:
        """获取regime→物种映射摘要（双层+文明分配）。"""
        summary = {}
        for regime in RegimeMap.REGIME_TYPES:
            for appetite in RiskAppetiteEngine.RISK_STATES:
                alloc = RiskAppetiteEngine._compute_civilization_allocation(appetite, 0.7)
                core_budget = alloc["core_weight"]
                hunter_budget = alloc["hunter_weight"]

                core_allocs = cls._compute_layer_allocations(regime, "core")
                hunter_allocs = cls._compute_layer_allocations(regime, "hunter")

                active_species = []
                for sid, weight in sorted(core_allocs.items(), key=lambda x: -x[1]):
                    config = SPECIES_REGISTRY[sid]
                    active_species.append({
                        "species_id": sid,
                        "display_name": config.display_name,
                        "weight": round(weight * core_budget, 3),
                        "layer": "core",
                    })
                for sid, weight in sorted(hunter_allocs.items(), key=lambda x: -x[1]):
                    config = SPECIES_REGISTRY[sid]
                    active_species.append({
                        "species_id": sid,
                        "display_name": config.display_name,
                        "weight": round(weight * hunter_budget, 3),
                        "layer": "hunter",
                    })

                key = f"{regime}_{appetite}"
                summary[key] = {
                    "regime": regime,
                    "risk_appetite": appetite,
                    "core_budget": round(core_budget, 3),
                    "hunter_budget": round(hunter_budget, 3),
                    "active_species": active_species,
                    "n_species": len(active_species),
                }

        return summary


class RegimeRouter(CivilizationRouter):
    """向后兼容: RegimeRouter现在委托给CivilizationRouter。

    默认使用固定60/40分配（不使用RiskAppetite），
    但可通过参数启用文明路由。
    """
    CORE_ALLOCATION = 0.60
    HUNTER_ALLOCATION = 0.40

    @classmethod
    def route(cls, current_regime: str = None,
              regime_map: Dict[str, str] = None,
              date_str: str = None,
              performance_hints: Dict[str, float] = None,
              cs_df=None,
              enable_civilization_router: bool = True) -> Dict[str, float]:
        """路由物种权重。

        Args:
            enable_civilization_router: True=使用RiskAppetite动态分配,
                                        False=使用固定60/40
        """
        if current_regime is None:
            if regime_map and date_str:
                current_regime = regime_map.get(date_str, "sideways")
            else:
                current_regime = cls._detect_current_regime()

        if enable_civilization_router and cs_df is not None:
            return CivilizationRouter.route(
                current_regime=current_regime,
                cs_df=cs_df,
                performance_hints=performance_hints,
            )

        return cls._dual_layer_route(
            current_regime,
            cls.CORE_ALLOCATION,
            cls.HUNTER_ALLOCATION,
            performance_hints,
        )

    @classmethod
    def route_history(cls, regime_map: Dict[str, str],
                      cs_df=None,
                      performance_history: Dict[str, Dict[str, float]] = None,
                      enable_civilization_router: bool = True) -> Dict[str, Dict[str, float]]:
        """历史路由。"""
        if enable_civilization_router and cs_df is not None:
            return CivilizationRouter.route_history(
                regime_map, cs_df, performance_history
            )

        result = {}
        for date_str, regime in regime_map.items():
            perf_hints = None
            if performance_history and date_str in performance_history:
                perf_hints = performance_history[date_str]
            result[date_str] = cls._dual_layer_route(
                regime,
                cls.CORE_ALLOCATION,
                cls.HUNTER_ALLOCATION,
                perf_hints,
            )
        return result

    @classmethod
    def _compute_allocations(cls, regime: str) -> Dict[str, float]:
        """旧版单层路由（向后兼容）。"""
        raw_weights = {}
        for species_id, config in SPECIES_REGISTRY.items():
            affinity = config.regime_affinity.get(regime, 0.0)
            if affinity > 0:
                raw_weights[species_id] = affinity

        if not raw_weights:
            for species_id, config in SPECIES_REGISTRY.items():
                max_affinity = max(config.regime_affinity.values()) if config.regime_affinity else 0
                if max_affinity > 0:
                    raw_weights[species_id] = max_affinity * 0.3

        if not raw_weights:
            fallback = 1.0 / len(SPECIES_REGISTRY)
            return {sid: fallback for sid in SPECIES_REGISTRY}

        total = sum(raw_weights.values())
        return {sid: w / total for sid, w in raw_weights.items()}
