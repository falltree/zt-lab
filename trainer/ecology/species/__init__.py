"""Alpha Species System - Alpha物种系统（双层文明 + 文明路由）。

Core Civilization（核心生存层）:
- trend_follower: 趋势跟踪物种 (bull市场激活)
- mean_reverter: 均值回归物种 (sideways市场激活)
- defensive: 防御物种 (bear市场激活)
- volatility_harvester: 波动率收割物种 (volatile市场激活)
- momentum_rider: 动量骑手物种 (bull后期激活)
- crisis_survivor: 危机生存物种 (panic/liquidity_crisis激活)

Hunter Civilization（猎手进攻层）:
- smallcap_hunter: 小盘猎手 (捕捉小市值短期爆发)
- momentum_breakout: 动量突破 (强势突破行情)
- liquidity_raider: 流动性突袭 (流动性突变超额收益)
- sentiment_chaser: 情绪追踪 (市场情绪极端反转)
- volatility_predator: 波动猎食 (高波动中猎取极端收益)

Civilization Router（文明路由器）:
- 根据RiskAppetite动态切换Core/Hunter主导权
- risk_on: Hunter 70% / Core 30%
- neutral: Core 60% / Hunter 40%
- risk_off: Core 85% / Hunter 15%

Anti-Consensus Engine（反共识引擎）:
- Hunter Fitness增加uniqueness_bonus和consensus_penalty
- Meta Allocation合并时Hunter与Core重叠部分降权
"""
from trainer.ecology.species.species_config import (
    SpeciesConfig, SPECIES_REGISTRY, get_core_species, get_hunter_species
)
from trainer.ecology.species.species_archive import SpeciesArchive
from trainer.ecology.species.regime_router import RegimeRouter, CivilizationRouter
from trainer.ecology.species.risk_appetite import RiskAppetiteEngine
from trainer.ecology.species.meta_allocation import MetaAllocation

__all__ = [
    "SpeciesConfig",
    "SPECIES_REGISTRY",
    "get_core_species",
    "get_hunter_species",
    "SpeciesArchive",
    "RegimeRouter",
    "CivilizationRouter",
    "RiskAppetiteEngine",
    "MetaAllocation",
]
