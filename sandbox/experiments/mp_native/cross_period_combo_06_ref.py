"""cross_period_combo_06_ref — 06_cross_period_combo.py 的引用包装

由于 Python 模块名不能以数字开头, 本模块通过 importlib 动态加载 06 文件,
重新导出其纯 polars 函数和常量, 供 10_extended_combo_exploration.py 使用。
"""
import importlib.util
from pathlib import Path

_MP_NATIVE = Path(__file__).parent

_spec = importlib.util.spec_from_file_location(
    "phase6_cross_period_combo_ref",
    str(_MP_NATIVE / "06_cross_period_combo.py"),
)
phase6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase6)

# 重新导出数据加载函数
load_daily_cs = phase6.load_daily_cs
load_min60_eod = phase6.load_min60_eod
load_close_prices = phase6.load_close_prices

# 重新导出分位/状态掩码函数
add_daily_quantiles = phase6.add_daily_quantiles
add_min60_quantiles = phase6.add_min60_quantiles
daily_state_mask = phase6.daily_state_mask
min60_state_mask = phase6.min60_state_mask

# 重新导出常量
STATE_TYPES = phase6.STATE_TYPES
Z_P10 = phase6.Z_P10
Z_P30 = phase6.Z_P30
Z_P70 = phase6.Z_P70
Z_P90 = phase6.Z_P90
ROLL_WINDOW_D = phase6.ROLL_WINDOW_D
ROLL_WINDOW_M = phase6.ROLL_WINDOW_M

# IC 相关常量 (来自 phase2, 通过 phase6 间接导出)
IC_PERIODS = phase6.IC_PERIODS
MIN_SAMPLE_COUNT = 30
MIN_ACTIVE_PER_DAY = 5

# 路径
OUTPUT_DIR = phase6.OUTPUT_DIR
CS_DAILY_DIR = phase6.CS_DAILY_DIR
CS_MIN60_DIR = phase6.CS_MIN60_DIR

# 原试点因子 (5个)
PILOT_FACTORS = phase6.PILOT_FACTORS
