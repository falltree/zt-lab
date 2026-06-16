"""Species Config - 物种配置定义。

每个物种定义:
- 因子偏好 (哪些因子在该市场环境下更有效)
- Fitness权重 (不同物种优化目标不同)
- Portfolio约束 (趋势物种持仓集中，防御物种持仓分散)
- Regime偏好 (物种在哪些市场环境下激活)
- 进化参数 (物种专属pop_size/generations/early_stop)
- 生态参数 (灭绝阈值/最大寿命/拥挤死亡)
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class SpeciesConfig:
    """物种配置"""
    species_id: str
    display_name: str
    description: str
    layer: str = "core"

    regime_affinity: Dict[str, float] = field(default_factory=dict)
    factor_bias: Dict[str, float] = field(default_factory=dict)
    factor_whitelist: Optional[List[str]] = None
    factor_blacklist: Optional[List[str]] = None

    fitness_weights: Dict[str, float] = field(default_factory=dict)
    hunter_fitness_weights: Dict[str, float] = field(default_factory=dict)
    upside_capture_weight: float = 0.0

    topk_range: tuple = (10, 40)
    rebalance_range: tuple = (3, 10)
    concentration_preference: List[str] = field(default_factory=lambda: ["equal_weight"])

    min_regime_sharpe: float = 0.0
    min_ic: float = 0.01

    evo_pop_size: int = 12
    evo_generations: int = 16
    early_stop_patience: int = 6

    daily_pop_size: int = 6
    daily_generations: int = 6
    daily_early_stop: int = 3

    extinction_sharpe: float = -0.5
    max_age_days: int = 90
    crowding_death_ic: float = -0.02
    hunter_constraints: Dict = field(default_factory=dict)
    allowed_factor_groups: Optional[List[str]] = None


SPECIES_REGISTRY: Dict[str, SpeciesConfig] = {
    "trend_follower": SpeciesConfig(
        species_id="trend_follower",
        display_name="趋势跟踪",
        description="牛市/上升趋势中捕捉动量，重仓趋势因子",
        layer="core",
        regime_affinity={"bull": 1.0, "volatile": 0.3},
        factor_bias={"macd": 1.5, "dmi": 1.3, "boll": 1.2, "vol": 1.1},
        allowed_factor_groups=["macd", "dmi", "boll", "vol", "adtm", "dxqr", "zlcc", "activity"],
        fitness_weights={
            "w_sharpe": 0.30, "w_ann_ret": 0.20, "w_ic": 0.15,
            "w_ic_ir": 0.10, "w_ecology": 0.10, "w_diversity": 0.15,
            "p_turnover": 0.10, "p_drawdown": 0.20, "p_crowding": 0.10,
            "p_exposure": 0.05, "p_entropy": 0.10, "p_regime": 0.15,
            "p_diversity": 0.10,
        },
        topk_range=(15, 30),
        rebalance_range=(3, 7),
        concentration_preference=["score_weighted", "softmax"],
        min_regime_sharpe=0.5,
        min_ic=0.02,
        evo_pop_size=12,
        evo_generations=16,
        early_stop_patience=5,
        daily_pop_size=6,
        daily_generations=6,
        daily_early_stop=3,
        extinction_sharpe=-0.3,
        max_age_days=60,
    ),
    "mean_reverter": SpeciesConfig(
        species_id="mean_reverter",
        display_name="均值回归",
        description="震荡市中捕捉超买超卖回归，重仓反转因子",
        layer="core",
        regime_affinity={"sideways": 1.0, "volatile": 0.4},
        factor_bias={"rsi": 1.5, "kdj": 1.4, "cci": 1.3, "boll": 1.2},
        allowed_factor_groups=["rsi", "kdj", "cci", "boll", "dxqr", "zlcc", "valuation"],
        fitness_weights={
            "w_sharpe": 0.20, "w_ann_ret": 0.10, "w_ic": 0.30,
            "w_ic_ir": 0.15, "w_ecology": 0.10, "w_diversity": 0.15,
            "p_turnover": 0.15, "p_drawdown": 0.20, "p_crowding": 0.10,
            "p_exposure": 0.05, "p_entropy": 0.10, "p_regime": 0.15,
            "p_diversity": 0.10,
        },
        topk_range=(20, 50),
        rebalance_range=(1, 5),
        concentration_preference=["equal_weight", "score_weighted"],
        min_regime_sharpe=0.3,
        min_ic=0.03,
        evo_pop_size=18,
        evo_generations=24,
        early_stop_patience=7,
        daily_pop_size=8,
        daily_generations=8,
        daily_early_stop=4,
        extinction_sharpe=-0.5,
        max_age_days=90,
    ),
    "defensive": SpeciesConfig(
        species_id="defensive",
        display_name="防御",
        description="熊市中控制回撤，重仓低波动因子",
        layer="core",
        regime_affinity={"bear": 1.0, "volatile": 0.5},
        factor_bias={"boll": 1.4, "vol": 1.3, "zlcc": 1.2, "adtm": 1.1},
        allowed_factor_groups=["boll", "vol", "zlcc", "adtm", "quality", "valuation", "dxqr"],
        fitness_weights={
            "w_sharpe": 0.15, "w_ann_ret": 0.05, "w_ic": 0.20,
            "w_ic_ir": 0.10, "w_ecology": 0.15, "w_diversity": 0.15,
            "p_turnover": 0.10, "p_drawdown": 0.40, "p_crowding": 0.10,
            "p_exposure": 0.05, "p_entropy": 0.10, "p_regime": 0.10,
            "p_diversity": 0.10,
        },
        topk_range=(30, 60),
        rebalance_range=(5, 10),
        concentration_preference=["equal_weight"],
        min_regime_sharpe=-0.5,
        min_ic=0.01,
        evo_pop_size=8,
        evo_generations=12,
        early_stop_patience=4,
        daily_pop_size=4,
        daily_generations=4,
        daily_early_stop=2,
        extinction_sharpe=-1.0,
        max_age_days=120,
    ),
    "volatility_harvester": SpeciesConfig(
        species_id="volatility_harvester",
        display_name="波动收割",
        description="高波动期捕捉突破和均值回归，重仓波动因子",
        layer="core",
        regime_affinity={"volatile": 1.0, "sideways": 0.3},
        factor_bias={"boll": 1.5, "cci": 1.4, "kdj": 1.3, "dxqr": 1.2},
        allowed_factor_groups=["boll", "cci", "kdj", "dxqr", "rsi", "vol", "activity"],
        fitness_weights={
            "w_sharpe": 0.25, "w_ann_ret": 0.15, "w_ic": 0.20,
            "w_ic_ir": 0.10, "w_ecology": 0.10, "w_diversity": 0.20,
            "p_turnover": 0.15, "p_drawdown": 0.25, "p_crowding": 0.10,
            "p_exposure": 0.05, "p_entropy": 0.10, "p_regime": 0.15,
            "p_diversity": 0.10,
        },
        topk_range=(15, 40),
        rebalance_range=(2, 7),
        concentration_preference=["score_weighted", "equal_weight"],
        min_regime_sharpe=0.0,
        min_ic=0.02,
        evo_pop_size=16,
        evo_generations=28,
        early_stop_patience=8,
        daily_pop_size=8,
        daily_generations=8,
        daily_early_stop=4,
        extinction_sharpe=-0.5,
        max_age_days=75,
    ),
    "momentum_rider": SpeciesConfig(
        species_id="momentum_rider",
        display_name="动量骑手",
        description="强势市场追涨，重仓动量因子",
        layer="core",
        regime_affinity={"bull": 0.8, "volatile": 0.2},
        factor_bias={"adtm": 1.5, "macd": 1.3, "vol": 1.2, "dmi": 1.2},
        allowed_factor_groups=["adtm", "macd", "vol", "dmi", "boll", "dxqr", "activity"],
        fitness_weights={
            "w_sharpe": 0.30, "w_ann_ret": 0.25, "w_ic": 0.10,
            "w_ic_ir": 0.05, "w_ecology": 0.10, "w_diversity": 0.20,
            "p_turnover": 0.10, "p_drawdown": 0.15, "p_crowding": 0.10,
            "p_exposure": 0.05, "p_entropy": 0.10, "p_regime": 0.20,
            "p_diversity": 0.10,
        },
        topk_range=(10, 25),
        rebalance_range=(3, 7),
        concentration_preference=["softmax", "score_weighted"],
        min_regime_sharpe=1.0,
        min_ic=0.01,
        evo_pop_size=10,
        evo_generations=10,
        early_stop_patience=4,
        daily_pop_size=5,
        daily_generations=5,
        daily_early_stop=2,
        extinction_sharpe=-0.3,
        max_age_days=45,
    ),
    "crisis_survivor": SpeciesConfig(
        species_id="crisis_survivor",
        display_name="危机生存",
        description="极端市场存活，极低回撤，极低换手",
        layer="core",
        regime_affinity={"bear": 0.8, "volatile": 0.6},
        factor_bias={"boll": 1.3, "vol": 1.5, "zlcc": 1.4, "dxqr": 1.2},
        allowed_factor_groups=["boll", "vol", "zlcc", "dxqr", "quality", "valuation", "size"],
        fitness_weights={
            "w_sharpe": 0.10, "w_ann_ret": 0.05, "w_ic": 0.15,
            "w_ic_ir": 0.10, "w_ecology": 0.15, "w_diversity": 0.20,
            "p_turnover": 0.20, "p_drawdown": 0.45, "p_crowding": 0.10,
            "p_exposure": 0.05, "p_entropy": 0.05, "p_regime": 0.05,
            "p_diversity": 0.10,
        },
        topk_range=(40, 80),
        rebalance_range=(7, 15),
        concentration_preference=["equal_weight"],
        min_regime_sharpe=-1.0,
        min_ic=0.005,
        evo_pop_size=20,
        evo_generations=30,
        early_stop_patience=10,
        daily_pop_size=10,
        daily_generations=10,
        daily_early_stop=5,
        extinction_sharpe=-1.5,
        max_age_days=180,
    ),
    "smallcap_hunter": SpeciesConfig(
        species_id="smallcap_hunter",
        display_name="小盘猎手",
        description="捕捉小市值股票短期爆发，高换手高淘汰",
        layer="hunter",
        regime_affinity={"bull": 0.6, "volatile": 0.8, "sideways": 0.3},
        factor_bias={"rsi": 1.8, "kdj": 1.6, "cci": 1.5, "adtm": 1.3},
        allowed_factor_groups=["rsi", "kdj", "cci", "adtm", "size", "activity", "vol"],
        fitness_weights={
            "w_sharpe": 0.45, "w_ann_ret": 0.35, "w_ic": 0.10,
            "w_ic_ir": 0.05, "w_ecology": 0.05, "w_diversity": 0.10,
            "p_turnover": 0.05, "p_drawdown": 0.10, "p_crowding": 0.05,
            "p_exposure": 0.02, "p_entropy": 0.05, "p_regime": 0.05,
            "p_diversity": 0.05,
        },
        hunter_fitness_weights={
            "w_ic": 0.40, "w_sharpe": 0.20,
            "w_smallcap_exposure": 0.20, "w_uniqueness": 0.20,
            "p_drawdown": 0.10, "p_crowding": 0.15,
        },
        hunter_constraints={
            "max_hs300_ratio": 0.0,
            "max_single_market_cap_wan": 2000000,
            "ban_top_n_by_cap": 1106,
            "ban_size_classes": ["mega_cap", "large_cap"],
        },
        upside_capture_weight=0.25,
        topk_range=(5, 20),
        rebalance_range=(1, 3),
        concentration_preference=["softmax", "score_weighted"],
        min_regime_sharpe=-2.0,
        min_ic=0.005,
        evo_pop_size=14,
        evo_generations=20,
        early_stop_patience=6,
        daily_pop_size=8,
        daily_generations=8,
        daily_early_stop=4,
        extinction_sharpe=-2.0,
        max_age_days=30,
        crowding_death_ic=-0.05,
    ),
    "momentum_breakout": SpeciesConfig(
        species_id="momentum_breakout",
        display_name="动量突破",
        description="捕捉强势突破行情，重仓动量爆发因子",
        layer="hunter",
        regime_affinity={"bull": 0.9, "volatile": 0.6},
        factor_bias={"macd": 1.8, "adtm": 1.7, "dmi": 1.5, "vol": 1.4},
        allowed_factor_groups=["macd", "adtm", "dmi", "vol", "boll", "activity", "sector"],
        fitness_weights={
            "w_sharpe": 0.40, "w_ann_ret": 0.35, "w_ic": 0.10,
            "w_ic_ir": 0.05, "w_ecology": 0.05, "w_diversity": 0.10,
            "p_turnover": 0.05, "p_drawdown": 0.10, "p_crowding": 0.05,
            "p_exposure": 0.02, "p_entropy": 0.05, "p_regime": 0.10,
            "p_diversity": 0.05,
        },
        hunter_fitness_weights={
            "w_ic": 0.40, "w_sharpe": 0.20,
            "w_smallcap_exposure": 0.20, "w_uniqueness": 0.20,
            "p_drawdown": 0.10, "p_crowding": 0.15,
        },
        hunter_constraints={
            "max_hs300_ratio": 0.05,
            "max_single_market_cap_wan": 3000000,
            "ban_top_n_by_cap": 553,
            "ban_size_classes": ["mega_cap"],
        },
        upside_capture_weight=0.30,
        topk_range=(5, 15),
        rebalance_range=(1, 3),
        concentration_preference=["softmax", "score_weighted"],
        min_regime_sharpe=-1.0,
        min_ic=0.005,
        evo_pop_size=12,
        evo_generations=16,
        early_stop_patience=5,
        daily_pop_size=6,
        daily_generations=6,
        daily_early_stop=3,
        extinction_sharpe=-1.5,
        max_age_days=25,
        crowding_death_ic=-0.04,
    ),
    "liquidity_raider": SpeciesConfig(
        species_id="liquidity_raider",
        display_name="流动性突袭",
        description="捕捉流动性突变带来的短期超额收益",
        layer="hunter",
        regime_affinity={"volatile": 0.9, "bull": 0.4, "sideways": 0.2},
        factor_bias={"vol": 1.8, "boll": 1.5, "cci": 1.4, "dxqr": 1.3},
        allowed_factor_groups=["vol", "boll", "cci", "dxqr", "activity", "size", "sector"],
        fitness_weights={
            "w_sharpe": 0.40, "w_ann_ret": 0.30, "w_ic": 0.15,
            "w_ic_ir": 0.05, "w_ecology": 0.05, "w_diversity": 0.10,
            "p_turnover": 0.05, "p_drawdown": 0.10, "p_crowding": 0.05,
            "p_exposure": 0.02, "p_entropy": 0.05, "p_regime": 0.10,
            "p_diversity": 0.05,
        },
        hunter_fitness_weights={
            "w_ic": 0.40, "w_sharpe": 0.20,
            "w_smallcap_exposure": 0.20, "w_uniqueness": 0.20,
            "p_drawdown": 0.10, "p_crowding": 0.15,
        },
        hunter_constraints={
            "max_hs300_ratio": 0.10,
            "max_single_market_cap_wan": 4000000,
            "ban_top_n_by_cap": 553,
            "ban_size_classes": ["mega_cap"],
        },
        upside_capture_weight=0.25,
        topk_range=(8, 25),
        rebalance_range=(1, 4),
        concentration_preference=["score_weighted", "softmax"],
        min_regime_sharpe=-1.5,
        min_ic=0.005,
        evo_pop_size=14,
        evo_generations=22,
        early_stop_patience=7,
        daily_pop_size=7,
        daily_generations=7,
        daily_early_stop=3,
        extinction_sharpe=-1.5,
        max_age_days=28,
        crowding_death_ic=-0.04,
    ),
    "sentiment_chaser": SpeciesConfig(
        species_id="sentiment_chaser",
        display_name="情绪追踪",
        description="捕捉市场情绪极端反转，重仓超买超卖因子",
        layer="hunter",
        regime_affinity={"volatile": 0.7, "bear": 0.5, "sideways": 0.4},
        factor_bias={"rsi": 1.9, "kdj": 1.7, "cci": 1.6, "boll": 1.3},
        allowed_factor_groups=["rsi", "kdj", "cci", "boll", "activity", "sector", "valuation"],
        fitness_weights={
            "w_sharpe": 0.35, "w_ann_ret": 0.30, "w_ic": 0.20,
            "w_ic_ir": 0.05, "w_ecology": 0.05, "w_diversity": 0.10,
            "p_turnover": 0.05, "p_drawdown": 0.10, "p_crowding": 0.05,
            "p_exposure": 0.02, "p_entropy": 0.05, "p_regime": 0.10,
            "p_diversity": 0.05,
        },
        hunter_fitness_weights={
            "w_ic": 0.40, "w_sharpe": 0.20,
            "w_smallcap_exposure": 0.20, "w_uniqueness": 0.20,
            "p_drawdown": 0.10, "p_crowding": 0.15,
        },
        hunter_constraints={
            "max_hs300_ratio": 0.10,
            "max_single_market_cap_wan": 4000000,
            "ban_top_n_by_cap": 553,
            "ban_size_classes": ["mega_cap"],
        },
        upside_capture_weight=0.25,
        topk_range=(5, 20),
        rebalance_range=(1, 3),
        concentration_preference=["softmax", "score_weighted"],
        min_regime_sharpe=-2.0,
        min_ic=0.005,
        evo_pop_size=12,
        evo_generations=18,
        early_stop_patience=5,
        daily_pop_size=6,
        daily_generations=6,
        daily_early_stop=3,
        extinction_sharpe=-2.0,
        max_age_days=25,
        crowding_death_ic=-0.05,
    ),
    "volatility_predator": SpeciesConfig(
        species_id="volatility_predator",
        display_name="波动猎食",
        description="在高波动中猎取极端收益，极短持仓周期",
        layer="hunter",
        regime_affinity={"volatile": 1.0, "bear": 0.6},
        factor_bias={"boll": 1.7, "cci": 1.6, "vol": 1.5, "kdj": 1.4},
        allowed_factor_groups=["boll", "cci", "vol", "kdj", "rsi", "activity", "size"],
        fitness_weights={
            "w_sharpe": 0.45, "w_ann_ret": 0.35, "w_ic": 0.10,
            "w_ic_ir": 0.05, "w_ecology": 0.05, "w_diversity": 0.10,
            "p_turnover": 0.05, "p_drawdown": 0.08, "p_crowding": 0.05,
            "p_exposure": 0.02, "p_entropy": 0.05, "p_regime": 0.10,
            "p_diversity": 0.05,
        },
        hunter_fitness_weights={
            "w_ic": 0.40, "w_sharpe": 0.20,
            "w_smallcap_exposure": 0.20, "w_uniqueness": 0.20,
            "p_drawdown": 0.10, "p_crowding": 0.15,
        },
        hunter_constraints={
            "max_hs300_ratio": 0.10,
            "max_single_market_cap_wan": 4000000,
            "ban_top_n_by_cap": 553,
            "ban_size_classes": ["mega_cap"],
        },
        upside_capture_weight=0.30,
        topk_range=(5, 15),
        rebalance_range=(1, 2),
        concentration_preference=["softmax"],
        min_regime_sharpe=-2.0,
        min_ic=0.005,
        evo_pop_size=16,
        evo_generations=24,
        early_stop_patience=8,
        daily_pop_size=8,
        daily_generations=8,
        daily_early_stop=4,
        extinction_sharpe=-2.0,
        max_age_days=20,
        crowding_death_ic=-0.05,
    ),
}


def get_core_species() -> Dict[str, SpeciesConfig]:
    return {sid: cfg for sid, cfg in SPECIES_REGISTRY.items() if cfg.layer == "core"}


def get_hunter_species() -> Dict[str, SpeciesConfig]:
    return {sid: cfg for sid, cfg in SPECIES_REGISTRY.items() if cfg.layer == "hunter"}
