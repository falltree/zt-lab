"""Evolution Environment - 演化环境。

环境层参数: epoch内全员相同，基因层不参与改写。"""
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class EvolutionEnvironment:
    """演化环境 - 造物主法则"""

    # 环境参数 (epoch内固定)
    dead_reserve_ratio: float = 0.1      # 死守底仓下限
    global_stop_loss: float = 0.0        # 全局止损 (0=关闭)
    max_leverage: float = 1.0            # 杠杆上限 (现货=1)

    # 季节参数 (跨epoch重采样)
    season_multipliers: Dict[str, float] = field(default_factory=lambda: {
        "winter": 0.5, "spring": 1.0, "summer": 1.5, "autumn": 1.2
    })

    # 交易成本
    commission_rate: float = 0.001       # 佣金率
    slippage_rate: float = 0.001         # 滑点率
    stamp_tax_rate: float = 0.001        # 印花税率
