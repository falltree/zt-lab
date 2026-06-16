"""Genome Schema - Alpha基因组结构定义。

Genome是自进化Alpha Ecology OS的核心数据结构，定义了Alpha的完整配置。
6层基因组: Factor Genome + CS Genome + Portfolio Genome + Ecology Genome
         + RegimeAware Genome + DynamicWindow Genome
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime


@dataclass
class FactorGene:
    """因子基因 - 单个因子的配置"""
    name: str                    # 因子名称 (e.g., "macd", "rsi", "boll_width")
    enabled: bool = True         # 是否启用
    weight: float = 1.0          # 因子权重
    params: Dict[str, Any] = field(default_factory=dict)  # 因子参数 (e.g., {"fast": 12, "slow": 26})


@dataclass
class FactorGenome:
    """因子基因组 - 决定哪些因子启用、权重、参数"""
    factors: Dict[str, FactorGene] = field(default_factory=dict)

    # 支持的因子列表
    SUPPORTED_FACTORS = [
        "macd", "rsi", "kdj", "dmi", "cci", "adtm", "boll", "vol",
        "dxqr", "zlcc",
    ]


@dataclass
class CSGenome:
    """横截面基因组 - 决定排序/标准化/组合方式"""
    rank_method: str = "zscore"        # zscore | rank | percentile | robust_rank
    combine_method: str = "weighted_sum"  # weighted_sum | rank_fusion | geometric
    neutralization: str = "none"       # none | marketcap | industry

    RANK_METHODS = ["zscore", "rank", "percentile", "robust_rank"]
    COMBINE_METHODS = ["weighted_sum", "rank_fusion", "geometric"]
    NEUTRALIZATION_METHODS = ["none", "marketcap", "industry"]


@dataclass
class PortfolioGenome:
    """组合基因组 - 决定组合结构和调仓逻辑"""
    topk: int = 50                     # 选股数量
    rebalance_days: int = 5            # 调仓周期(天)
    max_position: float = 0.03         # 单股最大仓位
    sector_cap: float = 0.20           # 行业最大仓位
    min_liquidity: float = 0.0         # 最低流动性要求
    max_drawdown_stop: float = 0.15    # 最大回撤止损线
    rebalance_mode: str = "fixed"      # fixed | adaptive | momentum_trigger
    concentration_mode: str = "equal_weight"  # equal_weight | score_weighted | softmax

    REBALANCE_MODES = ["fixed", "adaptive", "momentum_trigger"]
    CONCENTRATION_MODES = ["equal_weight", "score_weighted", "softmax"]


@dataclass
class EcologyGenome:
    """生态基因组 - Alpha生态控制参数"""
    crowding_penalty: float = 0.7       # 拥挤惩罚系数
    entropy_target: float = 0.5         # 熵目标值
    diversification_weight: float = 0.8 # 分散化权重
    allocation_temperature: float = 1.2 # 分配温度(softmax)


@dataclass
class RegimeAwareGenome:
    """Regime感知基因组 - 不同市场状态使用不同因子权重"""
    regime_weights: Dict[str, Dict[str, float]] = field(default_factory=dict)
    enabled: bool = False

    REGIME_TYPES = ["bull", "bear", "sideways", "panic", "volatility_expansion", "liquidity_crisis"]


@dataclass
class DynamicWindowGenome:
    """动态窗口基因组 - 不同regime使用不同因子参数窗口"""
    regime_params: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    enabled: bool = False

    REGIME_TYPES = ["bull", "bear", "sideways", "panic", "volatility_expansion", "liquidity_crisis"]


@dataclass
class Genome:
    """Alpha完整基因组 - 6层基因组的容器"""
    genome_id: str = ""                 # 唯一标识 (e.g., "g_20260527_0001")
    generation: int = 0                 # 代数
    parent_ids: List[str] = field(default_factory=list)  # 父代ID
    created_at: str = ""                # 创建时间

    factor_genome: FactorGenome = field(default_factory=FactorGenome)
    cs_genome: CSGenome = field(default_factory=CSGenome)
    portfolio_genome: PortfolioGenome = field(default_factory=PortfolioGenome)
    ecology_genome: EcologyGenome = field(default_factory=EcologyGenome)
    regime_aware_genome: RegimeAwareGenome = field(default_factory=RegimeAwareGenome)
    dynamic_window_genome: DynamicWindowGenome = field(default_factory=DynamicWindowGenome)

    # Fitness (evaluated later)
    fitness_score: float = 0.0
    fitness_details: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not self.genome_id:
            self.genome_id = f"g_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{id(self) % 10000:04d}"
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
