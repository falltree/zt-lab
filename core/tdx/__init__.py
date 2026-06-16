"""
通达信兼容层 - 工业级量化系统的数学核心
提供通达信标准函数的统一实现，确保所有因子使用一致的计算逻辑
"""
from core.tdx.rolling_ops import (
    tdx_sum,
    tdx_ma,
    tdx_hhv,
    tdx_llv,
    tdx_std,
    tdx_avedev
)
from core.tdx.stat_ops import (
    tdx_sma,
    tdx_ema
)
from core.tdx.logical_ops import (
    tdx_cross,
    tdx_count,
    tdx_every
)
from core.tdx.reference_ops import (
    tdx_ref,
    tdx_barslast
)

__all__ = [
    # Rolling ops
    'tdx_sum',
    'tdx_ma',
    'tdx_hhv',
    'tdx_llv',
    'tdx_std',
    'tdx_avedev',
    # Stat ops
    'tdx_sma',
    'tdx_ema',
    # Logical ops
    'tdx_cross',
    'tdx_count',
    'tdx_every',
    # Reference ops
    'tdx_ref',
    'tdx_barslast'
]
