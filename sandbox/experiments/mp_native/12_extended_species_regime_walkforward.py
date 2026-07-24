"""MP-Native Phase 11: 扩展物种 + Regime 检测 + 2022-2026 Walkforward 验证

用户要求 (Task #119):
  "如果步骤3出现新的成功, 则进行熊市专属物种, 和震荡专属物种的探索,
   并且集成regime检测, 在熊市和震荡市场能够及时进行物种切换
   (最多切换约65%, 保留部分强势物种)"

Task #118 结果: 233 个高质量 combo (|IC|>0.05 AND stab>0.7), 全部是 index combo
  Top combo: D_adtm_extreme_high__I_szzz_vol_20d_extreme_low (IC=0.139, stab=1.0)
  强势模式:
    1. 个股 extreme_high + 指数 vol_20d extreme_low (逆势强势)
    2. 个股 trend_dn + 指数 above_ma20 extreme_high (强势回调反弹)
    3. 个股 trend_dn + 指数 ret_20d break_down_p70 (大盘普跌反弹)
    4. 个股 extreme_low + 指数 extreme_low (双重超卖)

本阶段:
  1. 新增 5 个 Index 物种 (基于 233 个高质量 index combo)
  2. Regime 检测 (bull/bear/sideways) 基于 HS300 趋势
  3. 物种切换策略:
       bull:      100% 旧 5 物种 (跨周期)
       bear:      35% 旧物种 + 65% 新 index 物种 (双超卖+大盘普跌反弹)
       sideways:  50% 旧物种 + 50% 新 index 物种 (逆势强势+回调反弹)
  4. 7 窗口扩展型 Walkforward (2022-2026)

5 个新 Index 物种:
  - SP_IDX_STRONG_DIVERGENCE: 个股 extreme_high + 指数 vol_20d extreme_low (逆势强势)
  - SP_IDX_PULLBACK_REV:      个股 trend_dn + 指数 above_ma20 extreme_high (强势回调反弹)
  - SP_IDX_DUAL_OVERSOLD:     个股 extreme_low + 指数 extreme_low (双重超卖)
  - SP_IDX_BROAD_SELLOFF_BOUNCE: 个股 trend_dn + 指数 ret_20d break_down_p70 (大盘普跌反弹)
  - SP_IDX_TREND_SYNC:        个股 trend_up + 指数 above_ma20 extreme_high (注意: IC 为负, 反向)

Regime 检测 (基于 HS300):
  - bull:      HS300 close > MA20 AND ret_20d > 0
  - bear:      HS300 close < MA20 AND ret_20d < -0.05
  - sideways:  其他

输入:
  - storage/cs/daily/ (日线 CS, 2022-2026)
  - storage/cs/min60/ (60min CS, 2022-2026)
  - storage/raw/daily/ (收盘价 + 前向收益)
  - /home/falltree/tdxraw/index_daily/SH#000300.txt (HS300, regime 检测)
  - /home/falltree/tdxraw/index_daily/{SH#000300,SZ#399006,SH#999999}.txt (3 指数)

输出:
  - sandbox/experiments/mp_native/walkforward_ext_results.parquet (每日收益)
  - sandbox/experiments/mp_native/walkforward_ext_top20.parquet (top20)
  - sandbox/experiments/mp_native/walkforward_ext_summary.txt (报告)

用法:
  python3 sandbox/experiments/mp_native/12_extended_species_regime_walkforward.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
import gc
import json
from pathlib import Path
from datetime import date, timedelta, datetime
from itertools import combinations

import polars as pl
import numpy as np
import importlib.util

from core.path_guard import PathGuard

# ============== 动态导入 ==============
_MP_NATIVE = Path(__file__).parent

# Phase 6: 跨周期 combo 基础计算
_spec6 = importlib.util.spec_from_file_location(
    "phase6", str(_MP_NATIVE / "06_cross_period_combo.py"))
phase6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(phase6)

load_daily_cs = phase6.load_daily_cs
load_min60_eod = phase6.load_min60_eod
add_daily_quantiles = phase6.add_daily_quantiles
add_min60_quantiles = phase6.add_min60_quantiles
daily_state_mask = phase6.daily_state_mask
min60_state_mask = phase6.min60_state_mask
PILOT_FACTORS = phase6.PILOT_FACTORS  # ['rsi1', 'macd', 'k', 'vol', 'cci']
STATE_TYPES = phase6.STATE_TYPES
Z_P10 = phase6.Z_P10
Z_P30 = phase6.Z_P30
Z_P70 = phase6.Z_P70
Z_P90 = phase6.Z_P90

# Phase 2: load_close_prices
_spec2 = importlib.util.spec_from_file_location(
    "phase2", str(_MP_NATIVE / "02_intraday_event_ic.py"))
phase2 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(phase2)
load_close_prices = phase2.load_close_prices
IC_PERIODS = phase2.IC_PERIODS

# Phase 3: fast IC
_spec3 = importlib.util.spec_from_file_location(
    "phase3", str(_MP_NATIVE / "03_combo_genome_discovery.py"))
phase3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(phase3)
compute_ic_from_mask_fast = phase3.compute_ic_from_mask_fast

# Phase 7: 物种分类 + 选股
_spec7 = importlib.util.spec_from_file_location(
    "phase7", str(_MP_NATIVE / "07_cross_period_species.py"))
phase7 = importlib.util.module_from_spec(_spec7)
_spec7.loader.exec_module(phase7)
CROSS_SPECIES_DEFINITIONS = phase7.CROSS_SPECIES_DEFINITIONS
classify_combo_to_species = phase7.classify_combo_to_species
select_top20_per_species = phase7.select_top20_per_species
select_final_top20_diverse = phase7.select_final_top20_diverse

# Phase 5: 回测
_spec5 = importlib.util.spec_from_file_location(
    "phase5", str(_MP_NATIVE / "05_mp_native_backtest.py"))
phase5 = importlib.util.module_from_spec(_spec5)
_spec5.loader.exec_module(phase5)
backtest_top20 = phase5.backtest_top20
backtest_baseline = phase5.backtest_baseline

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"

# ============== 扩展因子 (用于 index combo 探索) ==============
EXTENDED_FACTORS = [
    "rsi1", "macd", "k", "vol", "cci",
    "dif", "dea", "d", "j", "bb", "band_width",
    "adx", "pdi", "mdi", "mavol5", "mavol35", "adtm", "rsi2",
]

# ============== Index 配置 ==============
INDEX_DIR = Path("/home/falltree/tdxraw/index_daily")
INDEX_FILES = {
    "hs300": "SH#000300.txt",
    "szcz": "SZ#399006.txt",
    "szzz": "SH#999999.txt",
}
INDEX_FEATURES = ["ret_5d", "ret_20d", "vol_20d", "rsi_14", "above_ma5", "above_ma20"]

# ============== Regime 物种权重配置 ==============
# 用户要求: "最多切换约65%, 保留部分强势物种"
REGIME_SPECIES_WEIGHTS = {
    "bull": {
        # 100% 旧跨周期物种 (5物种)
        "old_weight": 1.0,
        "new_weight": 0.0,
        "new_species": [],  # 不使用新物种
    },
    "bear": {
        # 35% 旧物种 + 65% 新物种 (双超卖+大盘普跌反弹)
        "old_weight": 0.35,
        "new_weight": 0.65,
        "new_species": ["SP_IDX_DUAL_OVERSOLD", "SP_IDX_BROAD_SELLOFF_BOUNCE",
                        "SP_IDX_PULLBACK_REV"],
    },
    "sideways": {
        # 50% 旧物种 + 50% 新物种 (逆势强势+回调反弹)
        "old_weight": 0.50,
        "new_weight": 0.50,
        "new_species": ["SP_IDX_STRONG_DIVERGENCE", "SP_IDX_PULLBACK_REV",
                        "SP_IDX_DUAL_OVERSOLD"],
    },
}

# ============== 5 个新 Index 物种定义 ==============
INDEX_SPECIES_DEFINITIONS = {
    "SP_IDX_STRONG_DIVERGENCE": {
        "description": "逆势强势: 个股 extreme_high + 指数 vol_20d extreme_low (市场低波动+个股超买)",
        "state_pairs": [
            ("extreme_high", "extreme_low"),
        ],
        "idx_features": ["vol_20d"],
        "stock_period": "daily",  # D_factor
        "min_abs_ic": 0.05,
    },
    "SP_IDX_PULLBACK_REV": {
        "description": "强势回调反弹: 个股 trend_dn + 指数 above_ma20 extreme_high (大盘强势+个股回调)",
        "state_pairs": [
            ("trend_dn", "extreme_high"),
        ],
        "idx_features": ["above_ma20"],
        "stock_period": "daily",
        "min_abs_ic": 0.05,
    },
    "SP_IDX_DUAL_OVERSOLD": {
        "description": "双重超卖: 个股 extreme_low + 指数 extreme_low (个股+指数同步超卖)",
        "state_pairs": [
            ("extreme_low", "extreme_low"),
        ],
        "idx_features": ["ret_20d", "rsi_14"],  # 指数 ret_20d 或 rsi_14 extreme_low
        "stock_period": "daily",
        "min_abs_ic": 0.05,
    },
    "SP_IDX_BROAD_SELLOFF_BOUNCE": {
        "description": "大盘普跌反弹: 个股 trend_dn + 指数 ret_20d break_down_p70 (大盘破位+个股下跌)",
        "state_pairs": [
            ("trend_dn", "break_down_p70"),
        ],
        "idx_features": ["ret_20d"],
        "stock_period": "daily",
        "min_abs_ic": 0.05,
    },
    "SP_IDX_TREND_SYNC": {
        "description": "趋势同步反转: 个股 trend_up + 指数 above_ma20 extreme_high (注意 IC 为负, 反向)",
        "state_pairs": [
            ("trend_up", "extreme_high"),
        ],
        "idx_features": ["above_ma20"],
        "stock_period": "daily",
        "min_abs_ic": 0.05,
    },
}


# ============== Walkforward 窗口定义 (与 Phase 9 一致) ==============
WALKFORWARD_WINDOWS = [
    {"id": 1, "train": (date(2022, 1, 1), date(2022, 12, 31)), "test": (date(2023, 1, 1), date(2023, 6, 30))},
    {"id": 2, "train": (date(2022, 1, 1), date(2023, 6, 30)), "test": (date(2023, 7, 1), date(2023, 12, 31))},
    {"id": 3, "train": (date(2022, 1, 1), date(2023, 12, 31)), "test": (date(2024, 1, 1), date(2024, 6, 30))},
    {"id": 4, "train": (date(2022, 1, 1), date(2024, 6, 30)), "test": (date(2024, 7, 1), date(2024, 12, 31))},
    {"id": 5, "train": (date(2022, 1, 1), date(2024, 12, 31)), "test": (date(2025, 1, 1), date(2025, 6, 30))},
    {"id": 6, "train": (date(2022, 1, 1), date(2025, 6, 30)), "test": (date(2025, 7, 1), date(2025, 12, 31))},
    {"id": 7, "train": (date(2022, 1, 1), date(2025, 12, 31)), "test": (date(2026, 1, 1), date(2026, 6, 30))},
]

# 筛选常量
IC_THRESHOLD = 0.003
STABILITY_THRESHOLD = 0.45
SUPPORT_MIN = 30
IC_THRESHOLD_INDEX = 0.02  # index combo 筛选更严 (高质量)
STABILITY_THRESHOLD_INDEX = 0.65

# numpy per-date 优化常量
MIN_ACTIVE_PER_DAY = 5


# ============== Index 数据加载 (复用 Phase 10) ==============

def load_index_ohlcv(index_key: str, start_date: date, end_date: date) -> pl.DataFrame:
    """从通达信指数日线文件加载 OHLCV"""
    filepath = INDEX_DIR / INDEX_FILES[index_key]
    if not filepath.exists():
        return pl.DataFrame()

    lines = filepath.read_text(encoding="gbk", errors="ignore").splitlines()
    if len(lines) < 3:
        return pl.DataFrame()

    records = []
    for line in lines[2:]:
        parts = line.strip().split(",")
        if len(parts) < 7:
            continue
        try:
            d = datetime.strptime(parts[0].strip(), "%Y/%m/%d").date()
            if d < start_date or d > end_date:
                continue
            records.append({
                "date": d,
                "open": float(parts[1]),
                "high": float(parts[2]),
                "low": float(parts[3]),
                "close": float(parts[4]),
                "volume": float(parts[5]),
            })
        except (ValueError, IndexError):
            continue

    if not records:
        return pl.DataFrame()

    return pl.DataFrame(records).sort("date")


def compute_index_features(idx_df: pl.DataFrame) -> pl.DataFrame:
    """计算指数技术特征"""
    df = idx_df.sort("date")
    df = df.with_columns([
        pl.col("close").pct_change(5).alias("ret_5d"),
        pl.col("close").pct_change(20).alias("ret_20d"),
        pl.col("close").pct_change().rolling_std(20).alias("vol_20d"),
    ])

    delta = pl.col("close").diff()
    gain = pl.when(delta > 0).then(delta).otherwise(0.0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0.0)
    avg_gain = gain.rolling_mean(14)
    avg_loss = loss.rolling_mean(14)
    rs = avg_gain / avg_loss
    df = df.with_columns([
        (100.0 - 100.0 / (1.0 + rs)).alias("rsi_14"),
    ])

    df = df.with_columns([
        pl.col("close").rolling_mean(5).alias("ma5"),
        pl.col("close").rolling_mean(20).alias("ma20"),
    ]).with_columns([
        (pl.col("close") > pl.col("ma5")).cast(pl.Float32).alias("above_ma5"),
        (pl.col("close") > pl.col("ma20")).cast(pl.Float32).alias("above_ma20"),
    ])
    return df


def add_index_quantiles(df: pl.DataFrame, feature: str, window: int = 120) -> pl.DataFrame:
    """为指数特征添加 rolling 分位列"""
    c = pl.col(feature)
    rm = c.rolling_mean(window)
    rs = c.rolling_std(window)
    exprs = [
        (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_idx_p10_{feature}"),
        (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_idx_p30_{feature}"),
        (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_idx_p70_{feature}"),
        (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_idx_p90_{feature}"),
        c.diff().cast(pl.Float32).alias(f"_idx_delta_{feature}"),
    ]
    return df.with_columns(exprs)


def index_state_mask(feature: str, state: str, idx_key: str = None) -> pl.Expr:
    """指数特征状态掩码

    Args:
        feature: 指数特征名 (ret_5d, vol_20d, ...)
        state: 6 状态之一
        idx_key: 指数 key (hs300/szcz/szzz)
            - None: 列名为 idx_{feature} 和 _idx_p10_{feature} (训练期, 单指数 join)
            - 非 None: 列名为 idx_{idx_key}_{feature} 和 _idx_{idx_key}_p10_{feature} (测试期, 多指数 join)
    """
    if idx_key is None:
        val_col = f"idx_{feature}"
        p10_col = f"_idx_p10_{feature}"
        p30_col = f"_idx_p30_{feature}"
        p70_col = f"_idx_p70_{feature}"
        p90_col = f"_idx_p90_{feature}"
        delta_col = f"_idx_delta_{feature}"
    else:
        val_col = f"idx_{idx_key}_{feature}"
        p10_col = f"_idx_{idx_key}_p10_{feature}"
        p30_col = f"_idx_{idx_key}_p30_{feature}"
        p70_col = f"_idx_{idx_key}_p70_{feature}"
        p90_col = f"_idx_{idx_key}_p90_{feature}"
        delta_col = f"_idx_{idx_key}_delta_{feature}"

    val = pl.col(val_col)
    p10 = pl.col(p10_col)
    p30 = pl.col(p30_col)
    p70 = pl.col(p70_col)
    p90 = pl.col(p90_col)
    delta = pl.col(delta_col)

    if state == "extreme_low":
        return val <= p10
    elif state == "extreme_high":
        return val >= p90
    elif state == "break_up_p30":
        prev = val - delta
        return (prev < p30) & (val >= p30)
    elif state == "break_down_p70":
        prev = val - delta
        return (prev > p70) & (val <= p70)
    elif state == "trend_up":
        return delta > 0
    elif state == "trend_dn":
        return delta < 0
    return pl.lit(False)


# ============== Regime 检测 ==============

def detect_regime_for_dates(start_date: date, end_date: date,
                             warmup_days: int = 50) -> pl.DataFrame:
    """检测每个交易日的 regime (bull/bear/sideways)

    基于 HS300:
      - bull:      close > MA20 AND ret_20d > 0
      - bear:      close < MA20 AND ret_20d < -0.05
      - sideways:  其他

    Returns:
        DataFrame [date, regime]
    """
    warmup_start = start_date - timedelta(days=warmup_days * 2)
    idx_df = load_index_ohlcv("hs300", warmup_start, end_date)
    if idx_df.is_empty():
        # 默认 sideways
        all_dates_df = pl.DataFrame({"date": [start_date]})
        return all_dates_df.with_columns(pl.lit("sideways").alias("regime"))

    df = idx_df.with_columns([
        pl.col("close").rolling_mean(20).alias("ma20"),
        pl.col("close").pct_change(20).alias("ret_20d"),
    ])

    df = df.with_columns(
        pl.when(
            (pl.col("close") > pl.col("ma20")) & (pl.col("ret_20d") > 0)
        ).then(pl.lit("bull"))
        .when(
            (pl.col("close") < pl.col("ma20")) & (pl.col("ret_20d") < -0.05)
        ).then(pl.lit("bear"))
        .otherwise(pl.lit("sideways"))
        .alias("regime")
    )

    df = df.filter(pl.col("date").is_between(start_date, end_date))
    return df.select(["date", "regime"]).sort("date")


# ============== numpy per-date 优化 IC 计算 (复用 Phase 10) ==============

def precompute_numpy_stats(df: pl.DataFrame) -> dict:
    """预计算 numpy 格式的每日统计量"""
    n_rows = len(df)
    dates = df["date"].to_numpy()

    date_changes = np.where(dates[:-1] != dates[1:])[0] + 1
    date_starts = np.concatenate([[0], date_changes])
    date_ends = np.concatenate([date_changes, [n_rows]])
    unique_dates = dates[date_starts]
    n_dates = len(unique_dates)

    date_idx = np.repeat(np.arange(n_dates), date_ends - date_starts).astype(np.int32)

    months = np.array([
        (d.strftime("%Y-%m") if hasattr(d, 'strftime') else str(d)[:7])
        for d in unique_dates
    ])
    unique_months, month_idx_per_date = np.unique(months, return_inverse=True)
    month_idx_per_date = month_idx_per_date.astype(np.int32)
    n_months = len(unique_months)

    periods = {}
    for n in IC_PERIODS:
        rr_col = f"_rr_{n}d"
        rr = df[rr_col].to_numpy().astype(np.float64)
        valid = ~np.isnan(rr)

        n_per_date = np.bincount(
            date_idx, weights=valid.astype(np.int32), minlength=n_dates
        ).astype(np.int32)

        rr_safe = np.where(valid, rr, 0.0)
        sum_rr = np.bincount(date_idx, weights=rr_safe, minlength=n_dates)
        rr2_safe = np.where(valid, rr ** 2, 0.0)
        sum_rr2 = np.bincount(date_idx, weights=rr2_safe, minlength=n_dates)

        mean_rr = np.where(n_per_date > 0, sum_rr / n_per_date, 0.0)
        var_pop = np.where(
            n_per_date > 0,
            sum_rr2 / np.maximum(n_per_date, 1) - mean_rr ** 2,
            0.0
        )
        var_pop = np.maximum(var_pop, 0.0)
        var_rr = np.where(
            n_per_date > 1,
            var_pop * n_per_date / (n_per_date - 1),
            0.0
        )

        periods[n] = {
            "rr": rr, "valid": valid,
            "n_per_date": n_per_date,
            "mean_rr_per_date": mean_rr,
            "var_rr_per_date": var_rr,
        }

    return {
        "date_idx": date_idx, "n_dates": n_dates,
        "month_idx_per_date": month_idx_per_date, "n_months": n_months,
        "unique_dates": unique_dates,
        "periods": periods,
    }


def precompute_state_arrays(df: pl.DataFrame, factors: list) -> dict:
    """预计算所有因子状态的 boolean numpy 数组"""
    arrays = {}
    for factor in factors:
        for state in STATE_TYPES:
            col = f"_ds_{factor}_{state}"
            df = df.with_columns(
                daily_state_mask(factor, state).cast(pl.Boolean).alias(col)
            )
    for factor in factors:
        for state in STATE_TYPES:
            col = f"_ms_{factor}_{state}"
            df = df.with_columns(
                min60_state_mask(factor, state).cast(pl.Boolean).alias(col)
            )

    for factor in factors:
        for state in STATE_TYPES:
            col = f"_ds_{factor}_{state}"
            arrays[col] = df[col].to_numpy()
        for state in STATE_TYPES:
            col = f"_ms_{factor}_{state}"
            arrays[col] = df[col].to_numpy()

    return arrays


def precompute_stock_perdate_stats(state_arrays: dict, np_stats: dict) -> dict:
    """预计算 stock 状态掩码的 per-date 统计量 (per-date 优化关键)"""
    date_idx = np_stats["date_idx"]
    n_dates = np_stats["n_dates"]

    result = {}
    for key, mask in state_arrays.items():
        mask_int = mask.astype(np.int32)
        mask_count = np.bincount(date_idx, weights=mask_int, minlength=n_dates).astype(np.float64)
        period_stats = {}
        for n in IC_PERIODS:
            p = np_stats["periods"][n]
            rr = p["rr"]
            valid = p["valid"]
            mask_valid = mask & valid
            mask_valid_int = mask_valid.astype(np.int32)
            na = np.bincount(date_idx, weights=mask_valid_int, minlength=n_dates).astype(np.float64)
            mask_valid_rr = np.where(mask_valid, rr, 0.0)
            sum_rr = np.bincount(date_idx, weights=mask_valid_rr, minlength=n_dates)
            period_stats[n] = {"na": na, "sum_rr": sum_rr}
        result[key] = {"mask_count": mask_count, "periods": period_stats}

    return result


def compute_ic_numpy_perdate(stock_stats: dict, idx_mask_per_date: np.ndarray,
                              np_stats: dict) -> dict:
    """使用 per-date 预计算统计量计算 IC (极速)"""
    n_dates = np_stats["n_dates"]
    month_idx = np_stats["month_idx_per_date"]
    n_months = np_stats["n_months"]

    idx_factor = idx_mask_per_date.astype(np.float64)

    n_total = int((stock_stats["mask_count"] * idx_factor).sum())
    if n_total < SUPPORT_MIN:
        return None

    FUSION_WEIGHTS = {"t1": 0.3, "t3": 0.5, "t5": 0.2}
    period_ics = {}
    t3_monthly_ics = []

    for n in IC_PERIODS:
        p = np_stats["periods"][n]
        n_per_date = p["n_per_date"]
        mean_rr = p["mean_rr_per_date"]
        var_rr = p["var_rr_per_date"]

        na = stock_stats["periods"][n]["na"] * idx_factor
        sum_rr = stock_stats["periods"][n]["sum_rr"] * idx_factor

        mean_rr_active = np.where(na > 0, sum_rr / np.maximum(na, 1.0), 0.0)
        n_minus_na = n_per_date - na
        ratio = np.where(n_minus_na > 0, na / np.maximum(n_minus_na, 1.0), 0.0)
        sqrt_ratio = np.sqrt(ratio)
        sqrt_var = np.sqrt(np.maximum(var_rr, 0.0))
        dic = sqrt_ratio * (mean_rr_active - mean_rr) / np.where(sqrt_var > 1e-4, sqrt_var, 1.0)

        valid_dates = (
            (na >= MIN_ACTIVE_PER_DAY)
            & (n_per_date >= 10)
            & (var_rr > 1e-8)
            & (n_minus_na > 0)
        )
        if not valid_dates.any():
            period_ics[n] = 0.0
            if n == IC_PERIODS[1]:
                t3_monthly_ics = []
            continue

        dic_valid = dic[valid_dates]
        period_ics[n] = float(dic_valid.mean())

        if n == IC_PERIODS[1]:
            valid_months = month_idx[valid_dates]
            monthly_sum = np.bincount(valid_months, weights=dic_valid, minlength=n_months)
            monthly_count = np.bincount(valid_months, minlength=n_months)
            mask_pos = monthly_count > 0
            t3_monthly_ics = (monthly_sum[mask_pos] / monthly_count[mask_pos]).tolist()

    fused = (FUSION_WEIGHTS["t1"] * period_ics[IC_PERIODS[0]]
             + FUSION_WEIGHTS["t3"] * period_ics[IC_PERIODS[1]]
             + FUSION_WEIGHTS["t5"] * period_ics[IC_PERIODS[2]])

    if t3_monthly_ics:
        stability = sum(1 for x in t3_monthly_ics if x > 0) / len(t3_monthly_ics)
        monthly_mean = sum(t3_monthly_ics) / len(t3_monthly_ics)
    else:
        stability = 0.0
        monthly_mean = 0.0

    return {
        "fused_ic": float(fused),
        "ic_t1": float(period_ics[IC_PERIODS[0]]),
        "ic_t3": float(period_ics[IC_PERIODS[1]]),
        "ic_t5": float(period_ics[IC_PERIODS[2]]),
        "monthly_mean_ic": float(monthly_mean),
        "stability": float(stability),
        "support": n_total,
        "n_months": len(t3_monthly_ics),
    }


def compute_ic_numpy_cs_combo(daily_mask_arr: np.ndarray, min60_mask_arr: np.ndarray,
                                np_stats: dict) -> dict:
    """CS 跨周期 combo 的 numpy IC 计算 (per-row mask → per-date 聚合)

    与 compute_ic_numpy_perdate 公式等价 (Pearson 二值变量 IC), 但 mask 是 per-row
    的 (daily_mask & min60_mask), 不能 per-date 分解.

    Args:
        daily_mask_arr: 日线状态 per-row boolean 数组
        min60_mask_arr: 60min 状态 per-row boolean 数组
        np_stats: precompute_numpy_stats 返回的统计量

    Returns:
        IC dict 或 None (support 不足)
    """
    n_dates = np_stats["n_dates"]
    date_idx = np_stats["date_idx"]
    month_idx = np_stats["month_idx_per_date"]
    n_months = np_stats["n_months"]

    # per-row combined mask
    combined = daily_mask_arr & min60_mask_arr
    n_total = int(combined.sum())
    if n_total < SUPPORT_MIN:
        return None

    FUSION_WEIGHTS = {"t1": 0.3, "t3": 0.5, "t5": 0.2}
    period_ics = {}
    t3_monthly_ics = []

    combined_int = combined.astype(np.int32)

    for n in IC_PERIODS:
        p = np_stats["periods"][n]
        rr = p["rr"]
        valid = p["valid"]
        n_per_date = p["n_per_date"]
        mean_rr = p["mean_rr_per_date"]
        var_rr = p["var_rr_per_date"]

        # per-row: combined & valid
        mask_valid = combined & valid
        mask_valid_int = mask_valid.astype(np.int32)
        mask_valid_rr = np.where(mask_valid, rr, 0.0)

        # per-date 聚合
        na = np.bincount(date_idx, weights=mask_valid_int, minlength=n_dates).astype(np.float64)
        sum_rr = np.bincount(date_idx, weights=mask_valid_rr, minlength=n_dates)

        mean_rr_active = np.where(na > 0, sum_rr / np.maximum(na, 1.0), 0.0)
        n_minus_na = n_per_date - na
        ratio = np.where(n_minus_na > 0, na / np.maximum(n_minus_na, 1.0), 0.0)
        sqrt_ratio = np.sqrt(ratio)
        sqrt_var = np.sqrt(np.maximum(var_rr, 0.0))
        dic = sqrt_ratio * (mean_rr_active - mean_rr) / np.where(sqrt_var > 1e-4, sqrt_var, 1.0)

        valid_dates = (
            (na >= MIN_ACTIVE_PER_DAY)
            & (n_per_date >= 10)
            & (var_rr > 1e-8)
            & (n_minus_na > 0)
        )
        if not valid_dates.any():
            period_ics[n] = 0.0
            if n == IC_PERIODS[1]:
                t3_monthly_ics = []
            continue

        dic_valid = dic[valid_dates]
        period_ics[n] = float(dic_valid.mean())

        if n == IC_PERIODS[1]:
            valid_months = month_idx[valid_dates]
            monthly_sum = np.bincount(valid_months, weights=dic_valid, minlength=n_months)
            monthly_count = np.bincount(valid_months, minlength=n_months)
            mask_pos = monthly_count > 0
            t3_monthly_ics = (monthly_sum[mask_pos] / monthly_count[mask_pos]).tolist()

    fused = (FUSION_WEIGHTS["t1"] * period_ics[IC_PERIODS[0]]
             + FUSION_WEIGHTS["t3"] * period_ics[IC_PERIODS[1]]
             + FUSION_WEIGHTS["t5"] * period_ics[IC_PERIODS[2]])

    if t3_monthly_ics:
        stability = sum(1 for x in t3_monthly_ics if x > 0) / len(t3_monthly_ics)
        monthly_mean = sum(t3_monthly_ics) / len(t3_monthly_ics)
    else:
        stability = 0.0
        monthly_mean = 0.0

    return {
        "fused_ic": float(fused),
        "ic_t1": float(period_ics[IC_PERIODS[0]]),
        "ic_t3": float(period_ics[IC_PERIODS[1]]),
        "ic_t5": float(period_ics[IC_PERIODS[2]]),
        "monthly_mean_ic": float(monthly_mean),
        "stability": float(stability),
        "support": n_total,
        "n_months": len(t3_monthly_ics),
    }


# ============== Phase A: 训练期 - 发现有效 combo ==============

def explore_old_combos_for_training(df_train: pl.DataFrame) -> pl.DataFrame:
    """训练期: 探索旧 CS 跨周期 combo (5 因子, 908 候选)

    优化版: 使用 numpy per-row + per-date 聚合 (替代 polars compute_ic_from_mask_fast)
      1. 预计算 np_stats (per-date rr 统计)
      2. 预计算 5 因子的日线/60min 状态 per-row boolean 数组 (各 5×6=30 个)
      3. 每个 combo: compute_ic_numpy_cs_combo(d_mask, m_mask, np_stats)

    与 Phase 9 一致, 用于构建旧 5 物种
    """
    # 0. 重排为 (date, symbol) — precompute_numpy_stats 要求日期连续
    df_train = df_train.sort(["date", "symbol"])

    # 1. 预计算 np_stats
    np_stats = precompute_numpy_stats(df_train)

    # 2. 预计算 5 因子的日线 + 60min 状态 per-row boolean 数组
    pilot_state_arrays = {}
    for factor in PILOT_FACTORS:
        for state in STATE_TYPES:
            col = f"_ds_{factor}_{state}"
            df_train = df_train.with_columns(
                daily_state_mask(factor, state).cast(pl.Boolean).alias(col)
            )
        for state in STATE_TYPES:
            col = f"_ms_{factor}_{state}"
            df_train = df_train.with_columns(
                min60_state_mask(factor, state).cast(pl.Boolean).alias(col)
            )
    for factor in PILOT_FACTORS:
        for state in STATE_TYPES:
            pilot_state_arrays[f"_ds_{factor}_{state}"] = df_train[f"_ds_{factor}_{state}"].to_numpy()
            pilot_state_arrays[f"_ms_{factor}_{state}"] = df_train[f"_ms_{factor}_{state}"].to_numpy()

    results = []

    # A. 同因子跨周期 combo (5×6×6=180)
    for factor in PILOT_FACTORS:
        for d_state in STATE_TYPES:
            d_mask = pilot_state_arrays[f"_ds_{factor}_{d_state}"]
            for m_state in STATE_TYPES:
                m_mask = pilot_state_arrays[f"_ms_{factor}_{m_state}"]
                ic_data = compute_ic_numpy_cs_combo(d_mask, m_mask, np_stats)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "same_factor_cross_period"
                ic_data["factor_a"] = factor
                ic_data["factor_b"] = factor
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{factor}_{d_state}__M_{factor}_{m_state}"
                results.append(ic_data)

    # B. 跨因子跨周期 combo (C(5,2)×2×36=720)
    for fa, fb in combinations(PILOT_FACTORS, 2):
        for d_state in STATE_TYPES:
            d_mask = pilot_state_arrays[f"_ds_{fa}_{d_state}"]
            for m_state in STATE_TYPES:
                m_mask = pilot_state_arrays[f"_ms_{fb}_{m_state}"]
                ic_data = compute_ic_numpy_cs_combo(d_mask, m_mask, np_stats)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "cross_factor_cross_period"
                ic_data["factor_a"] = fa
                ic_data["factor_b"] = fb
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{fa}_{d_state}__M_{fb}_{m_state}"
                results.append(ic_data)
        for d_state in STATE_TYPES:
            d_mask = pilot_state_arrays[f"_ds_{fb}_{d_state}"]
            for m_state in STATE_TYPES:
                m_mask = pilot_state_arrays[f"_ms_{fa}_{m_state}"]
                ic_data = compute_ic_numpy_cs_combo(d_mask, m_mask, np_stats)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "cross_factor_cross_period"
                ic_data["factor_a"] = fb
                ic_data["factor_b"] = fa
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{fb}_{d_state}__M_{fa}_{m_state}"
                results.append(ic_data)

    # C. 临界共振 (5×2×2=20)
    break_states = ["break_up_p30", "break_down_p70"]
    for factor in PILOT_FACTORS:
        for d_state in break_states:
            d_mask = pilot_state_arrays[f"_ds_{factor}_{d_state}"]
            for m_state in break_states:
                m_mask = pilot_state_arrays[f"_ms_{factor}_{m_state}"]
                ic_data = compute_ic_numpy_cs_combo(d_mask, m_mask, np_stats)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "critical_breakout_resonance"
                ic_data["factor_a"] = factor
                ic_data["factor_b"] = factor
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"CRIT_{factor}_{d_state}__{m_state}"
                results.append(ic_data)

    # 清理临时列
    cols_to_drop = [c for c in df_train.columns
                    if c.startswith("_ds_") or c.startswith("_ms_")]
    if cols_to_drop:
        df_train = df_train.drop(cols_to_drop)

    if not results:
        return pl.DataFrame()

    ic_df = pl.DataFrame(results)
    screened = ic_df.filter(
        (pl.col("fused_ic").abs() > IC_THRESHOLD)
        & (pl.col("stability") > STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
    )
    return screened


def explore_index_combos_for_training(df_train: pl.DataFrame, start_date: date,
                                       end_date: date) -> pl.DataFrame:
    """训练期: 探索 index combo (18 因子 × 6 状态 × 3 指数 × 6 特征 × 6 状态)

    使用 numpy per-date 优化 (742x 加速)
    """
    results = []
    factors = EXTENDED_FACTORS

    for idx_key in INDEX_FILES:
        print(f"    [Index: {idx_key}]")
        idx_df = load_index_ohlcv(idx_key, start_date - timedelta(days=300), end_date)
        if idx_df.is_empty():
            continue
        idx_df = compute_index_features(idx_df)
        for feat in INDEX_FEATURES:
            idx_df = add_index_quantiles(idx_df, feat)
        idx_df = idx_df.rename({f: f"idx_{f}" for f in INDEX_FEATURES})
        idx_df = idx_df.select(["date"] + [f"idx_{f}" for f in INDEX_FEATURES]
                               + [c for c in idx_df.columns if c.startswith("_idx_")])

        df_b = df_train.join(idx_df, on="date", how="inner").sort(["date", "symbol"])
        if df_b.is_empty():
            continue

        # 1. 预计算 numpy stats
        np_stats_b = precompute_numpy_stats(df_b)
        n_dates_b = np_stats_b["n_dates"]

        # 2. 预计算 stock 状态数组
        stock_arrays = precompute_state_arrays(df_b, factors)

        # 3. 预计算 stock per-date 统计
        stock_perdate_stats = precompute_stock_perdate_stats(stock_arrays, np_stats_b)

        # 4. 预计算 index 状态 per-date 数组 (对齐到 stock dates)
        idx_dates = idx_df["date"].to_numpy()
        dates_b = df_b["date"].to_numpy()
        unique_dates_b = np_stats_b["unique_dates"]
        date_to_idx_row = {d: i for i, d in enumerate(idx_dates)}
        idx_row_per_date = np.array([
            date_to_idx_row.get(d, -1) for d in unique_dates_b
        ], dtype=np.int64)
        valid_date_mask = idx_row_per_date >= 0

        idx_mask_per_date_arrays = {}
        for feat in INDEX_FEATURES:
            for state in STATE_TYPES:
                raw_mask = idx_df.select(
                    index_state_mask(feat, state).cast(pl.Boolean).alias("_m")
                )["_m"].to_numpy()
                aligned = np.zeros(n_dates_b, dtype=bool)
                aligned[valid_date_mask] = raw_mask[idx_row_per_date[valid_date_mask]]
                idx_mask_per_date_arrays[(feat, state)] = aligned

        # 5. combo 循环 — D (日线 factor × 指数 feature) + E (60min factor × 指数 feature)
        for factor in factors:
            for d_state in STATE_TYPES:
                stock_key = f"_ds_{factor}_{d_state}"
                for idx_state in STATE_TYPES:
                    for feat in INDEX_FEATURES:
                        ic_data = compute_ic_numpy_perdate(
                            stock_perdate_stats[stock_key],
                            idx_mask_per_date_arrays[(feat, idx_state)],
                            np_stats_b,
                        )
                        if ic_data is None:
                            continue
                        ic_data["combo_type"] = "stock_daily_x_index"
                        ic_data["factor_a"] = factor
                        ic_data["factor_b"] = f"idx_{idx_key}_{feat}"
                        ic_data["state_a"] = d_state
                        ic_data["state_b"] = idx_state
                        ic_data["event_signature"] = f"D_{factor}_{d_state}__I_{idx_key}_{feat}_{idx_state}"
                        results.append(ic_data)

            for m_state in STATE_TYPES:
                stock_key = f"_ms_{factor}_{m_state}"
                for idx_state in STATE_TYPES:
                    for feat in INDEX_FEATURES:
                        ic_data = compute_ic_numpy_perdate(
                            stock_perdate_stats[stock_key],
                            idx_mask_per_date_arrays[(feat, idx_state)],
                            np_stats_b,
                        )
                        if ic_data is None:
                            continue
                        ic_data["combo_type"] = "stock_min60_x_index"
                        ic_data["factor_a"] = factor
                        ic_data["factor_b"] = f"idx_{idx_key}_{feat}"
                        ic_data["state_a"] = m_state
                        ic_data["state_b"] = idx_state
                        ic_data["event_signature"] = f"M_{factor}_{m_state}__I_{idx_key}_{feat}_{idx_state}"
                        results.append(ic_data)

        del df_b, np_stats_b, stock_arrays, stock_perdate_stats, idx_mask_per_date_arrays
        gc.collect()

    if not results:
        return pl.DataFrame()

    ic_df = pl.DataFrame(results)
    # index combo 用更严的筛选 (高质量)
    screened = ic_df.filter(
        (pl.col("fused_ic").abs() > IC_THRESHOLD_INDEX)
        & (pl.col("stability") > STABILITY_THRESHOLD_INDEX)
        & (pl.col("support") >= SUPPORT_MIN)
    )
    return screened


# ============== 物种分类 (旧 + 新) ==============

def classify_index_combo_to_species(combo_row: dict) -> list:
    """将 index combo 分类到新 5 个 index 物种

    index combo event_signature 格式:
      D_{factor}_{state}__I_{idx_key}_{feat}_{idx_state}
      M_{factor}_{state}__I_{idx_key}_{feat}_{idx_state}

    解析策略: 已知 idx_state = state_b, idx_key ∈ {hs300, szcz, szzz},
              从 idx_part 末尾去掉 idx_state, 开头去掉 idx_key, 剩下是 feat
    """
    sig = combo_row["event_signature"]
    state_a = combo_row["state_a"]
    state_b = combo_row["state_b"]
    abs_ic = abs(combo_row["fused_ic"])

    # 只处理 D_ 开头的 (新物种定义基于 daily factor)
    if not sig.startswith("D_"):
        return []

    # 提取 idx_key 和 feat
    # D_{factor}_{state}__I_{idx_key}_{feat}_{idx_state}
    try:
        idx_part = sig.split("__I_")[1]  # {idx_key}_{feat}_{idx_state}
        # idx_state = state_b (已知)
        idx_state = state_b
        # 从末尾去掉 "_{idx_state}"
        suffix = "_" + idx_state
        if not idx_part.endswith(suffix):
            return []
        idx_key_feat = idx_part[:-len(suffix)]  # {idx_key}_{feat}

        # 尝试匹配 idx_key (hs300, szcz, szzz)
        idx_key = None
        feat = None
        for ik in ["hs300", "szcz", "szzz"]:
            if idx_key_feat.startswith(ik + "_"):
                idx_key = ik
                feat = idx_key_feat[len(ik) + 1:]
                break
        if idx_key is None or feat is None:
            return []
    except (IndexError, ValueError):
        return []

    species_list = []
    state_pair = (state_a, state_b)

    for sp_id, sp_def in INDEX_SPECIES_DEFINITIONS.items():
        # state_pairs 检查
        if state_pair not in sp_def["state_pairs"]:
            continue
        # idx_features 检查
        if feat not in sp_def["idx_features"]:
            continue
        # min_abs_ic 检查
        if abs_ic < sp_def["min_abs_ic"]:
            continue
        species_list.append(sp_id)

    return species_list


def build_all_species_event_map(old_combos: pl.DataFrame,
                                 index_combos: pl.DataFrame) -> pl.DataFrame:
    """构建所有物种 (旧 5 + 新 5) → combo 映射"""
    rows = []

    # 旧物种分类
    for r in old_combos.iter_rows(named=True):
        sp_list = classify_combo_to_species(r)
        for sp_id in sp_list:
            rows.append({
                "species_id": sp_id,
                "event_signature": r["event_signature"],
                "combo_type": r["combo_type"],
                "factor_a": r["factor_a"],
                "factor_b": r["factor_b"],
                "state_a": r["state_a"],
                "state_b": r["state_b"],
                "fused_ic": r["fused_ic"],
                "weight": abs(r["fused_ic"]),
                "species_class": "old",
            })

    # 新 index 物种分类
    for r in index_combos.iter_rows(named=True):
        sp_list = classify_index_combo_to_species(r)
        for sp_id in sp_list:
            rows.append({
                "species_id": sp_id,
                "event_signature": r["event_signature"],
                "combo_type": r["combo_type"],
                "factor_a": r["factor_a"],
                "factor_b": r["factor_b"],
                "state_a": r["state_a"],
                "state_b": r["state_b"],
                "fused_ic": r["fused_ic"],
                "weight": abs(r["fused_ic"]),
                "species_class": "new",
            })

    return pl.DataFrame(rows)


# ============== Phase B: 测试期 - 应用物种 + regime 切换 ==============

def _generate_combo_mask_expr(event_signature: str, factor_a: str, factor_b: str,
                               state_a: str, state_b: str) -> pl.Expr:
    """为单个 combo 生成 mask 表达式

    支持:
      - 旧 CS combo: D_{fa}_{sa}__M_{fb}_{sb}  → daily_state_mask(fa, sa) & min60_state_mask(fb, sb)
      - index combo: D_{fa}_{sa}__I_{idx_key}_{feat}_{sb}  → daily_state_mask(fa, sa) & index_state_mask(feat, sb, idx_key)
      - index combo: M_{fa}_{sa}__I_{idx_key}_{feat}_{sb}  → min60_state_mask(fa, sa) & index_state_mask(feat, sb, idx_key)
    """
    if event_signature.startswith("D_") and "__M_" in event_signature:
        # 旧 CS combo
        return daily_state_mask(factor_a, state_a) & min60_state_mask(factor_b, state_b)
    elif event_signature.startswith("D_") and "__I_" in event_signature:
        # index combo (daily factor × index feature)
        idx_part = event_signature.split("__I_")[1]  # {idx_key}_{feat}_{idx_state}
        # idx_state = state_b (已知)
        suffix = "_" + state_b
        if not idx_part.endswith(suffix):
            return pl.lit(False)
        idx_key_feat = idx_part[:-len(suffix)]
        # 尝试匹配 idx_key
        idx_key = None
        feat = None
        for ik in ["hs300", "szcz", "szzz"]:
            if idx_key_feat.startswith(ik + "_"):
                idx_key = ik
                feat = idx_key_feat[len(ik) + 1:]
                break
        if idx_key is None or feat is None:
            return pl.lit(False)
        return daily_state_mask(factor_a, state_a) & index_state_mask(feat, state_b, idx_key=idx_key)
    elif event_signature.startswith("M_") and "__I_" in event_signature:
        # index combo (60min factor × index feature)
        idx_part = event_signature.split("__I_")[1]
        suffix = "_" + state_b
        if not idx_part.endswith(suffix):
            return pl.lit(False)
        idx_key_feat = idx_part[:-len(suffix)]
        idx_key = None
        feat = None
        for ik in ["hs300", "szcz", "szzz"]:
            if idx_key_feat.startswith(ik + "_"):
                idx_key = ik
                feat = idx_key_feat[len(ik) + 1:]
                break
        if idx_key is None or feat is None:
            return pl.lit(False)
        return min60_state_mask(factor_a, state_a) & index_state_mask(feat, state_b, idx_key=idx_key)
    elif event_signature.startswith("CRIT_"):
        # 临界共振
        return daily_state_mask(factor_a, state_a) & min60_state_mask(factor_b, state_b)
    return pl.lit(False)


def apply_species_with_regime(df_test: pl.DataFrame,
                               species_event_map: pl.DataFrame,
                               regime_df: pl.DataFrame) -> pl.DataFrame:
    """在测试期数据上应用物种, 根据 regime 切换物种权重

    Args:
        df_test: 测试期数据 (含 rolling 分位 + index 分位)
        species_event_map: 训练期构建的所有物种 → combo 映射
        regime_df: [date, regime] 每日 regime

    Returns:
        final_top20 DataFrame [date, final_rank, species_id, symbol, species_score, norm_score, regime]
    """
    if species_event_map.is_empty():
        return pl.DataFrame()

    # 1. 为所有有效 combo 生成 mask
    unique_combos = species_event_map.select([
        "event_signature", "factor_a", "factor_b", "state_a", "state_b"
    ]).unique()

    for r in unique_combos.iter_rows(named=True):
        sig = r["event_signature"]
        mask = _generate_combo_mask_expr(sig, r["factor_a"], r["factor_b"],
                                          r["state_a"], r["state_b"])
        df_test = df_test.with_columns(mask.cast(pl.Boolean).alias(f"_mask_{sig}"))

    # 2. 计算每个物种的得分
    species_events = {}
    for r in species_event_map.iter_rows(named=True):
        sp_id = r["species_id"]
        if sp_id not in species_events:
            species_events[sp_id] = {
                "events": [], "total_weight": 0.0,
                "sum_ic": 0.0, "n_events": 0,
                "species_class": r["species_class"],
            }
        sig = r["event_signature"]
        mask_col = f"_mask_{sig}"
        species_events[sp_id]["events"].append({
            "signature": sig, "mask_col": mask_col,
            "weight": r["weight"], "fused_ic": r["fused_ic"],
        })
        species_events[sp_id]["total_weight"] += r["weight"]
        species_events[sp_id]["sum_ic"] += r["fused_ic"]
        species_events[sp_id]["n_events"] += 1

    # 3. 计算每个物种得分
    all_scores = []
    for sp_id, info in species_events.items():
        avg_ic = info["sum_ic"] / info["n_events"] if info["n_events"] > 0 else 0
        ic_sign = 1.0 if avg_ic > 0 else -1.0
        total_weight = info["total_weight"]
        if total_weight <= 0:
            continue

        valid_events = [ev for ev in info["events"] if ev["mask_col"] in df_test.columns]
        if not valid_events:
            continue

        trigger_cols = []
        for i, ev in enumerate(valid_events):
            col_name = f"_trig_{sp_id}_{i}"
            df_test = df_test.with_columns(
                (pl.col(ev["mask_col"]).cast(pl.Float32) * float(ev["weight"])).alias(col_name)
            )
            trigger_cols.append(col_name)

        score_expr = sum(pl.col(c) for c in trigger_cols) / float(total_weight) * ic_sign
        df_test = df_test.with_columns(score_expr.cast(pl.Float32).alias(f"_score_{sp_id}"))
        df_test = df_test.drop(trigger_cols)

        sp_scores = df_test.select([
            "date", "symbol",
            pl.col(f"_score_{sp_id}").alias("species_score"),
            pl.lit(sp_id).alias("species_id"),
            pl.lit(info["species_class"]).alias("species_class"),
        ]).filter(pl.col("species_score").abs() > 1e-6)
        all_scores.append(sp_scores)

    if not all_scores:
        return pl.DataFrame()

    scores_df = pl.concat(all_scores, how="diagonal_relaxed")

    # 4. 加入 regime
    scores_df = scores_df.join(regime_df, on="date", how="left")
    scores_df = scores_df.with_columns(
        pl.col("regime").fill_null("sideways")
    )

    # 5. 根据 regime 调整 species_score (应用权重)
    # bull:  old_weight=1.0, new_weight=0.0
    # bear:  old_weight=0.35, new_weight=0.65
    # sideways: old_weight=0.50, new_weight=0.50
    def _regime_weight(regime: str, species_class: str) -> float:
        cfg = REGIME_SPECIES_WEIGHTS.get(regime, REGIME_SPECIES_WEIGHTS["sideways"])
        if species_class == "old":
            return cfg["old_weight"]
        else:
            return cfg["new_weight"]

    # 应用 regime 权重
    scores_df = scores_df.with_columns(
        pl.when(pl.col("regime") == "bull")
        .then(pl.when(pl.col("species_class") == "old").then(1.0).otherwise(0.0))
        .when(pl.col("regime") == "bear")
        .then(pl.when(pl.col("species_class") == "old").then(0.35).otherwise(0.65))
        .otherwise(pl.when(pl.col("species_class") == "old").then(0.50).otherwise(0.50))
        .alias("regime_weight")
    )

    # 过滤权重=0 的物种 + 应用权重
    scores_df = scores_df.filter(pl.col("regime_weight") > 0).with_columns(
        (pl.col("species_score") * pl.col("regime_weight")).alias("species_score_weighted")
    )

    # 6. 选 top20 — 用加权得分
    top20_df = select_top20_per_species_with_weight(scores_df, top_n=20)
    if top20_df.is_empty():
        return pl.DataFrame()

    n_species = top20_df["species_id"].n_unique()
    final_top20 = select_final_top20_diverse_with_regime(top20_df, n_species=n_species, top_n=20)
    return final_top20


def select_top20_per_species_with_weight(scores_df: pl.DataFrame, top_n: int = 20) -> pl.DataFrame:
    """每个物种每日选 top_n (按 species_score_weighted 降序) + 物种内 rank 归一化"""
    if scores_df.is_empty():
        return pl.DataFrame()

    n_per_day_species = scores_df.group_by(["date", "species_id"]).len().rename({"len": "n_total"})
    scores_df = scores_df.join(n_per_day_species, on=["date", "species_id"], how="left")
    scores_df = scores_df.with_columns(
        (pl.col("species_score_weighted").rank(method="average", descending=True).over(["date", "species_id"])
         / pl.col("n_total")).alias("norm_score")
    )

    top20 = scores_df.with_columns(
        pl.col("species_score_weighted").rank(method="ordinal", descending=True).over(["date", "species_id"]).alias("rank")
    ).filter(pl.col("rank") <= top_n).sort(["date", "species_id", "rank"])

    return top20


def select_final_top20_diverse_with_regime(top20_df: pl.DataFrame, n_species: int,
                                            top_n: int = 20) -> pl.DataFrame:
    """跨物种多样性选股 (带 regime)

    策略: 根据 regime 调整每物种配额
      - bull: 旧物种配额 (5物种各 4)
      - bear: 新物种配额更大 (新物种各 5, 旧物种各 2)
      - sideways: 50/50 (旧物种各 3, 新物种各 3)
    """
    if top20_df.is_empty():
        return pl.DataFrame()

    # 每日每 regime 每物种配额
    # bull: 旧物种 4 配额, 新物种 0 (regime_weight=0 已过滤)
    # bear: 旧物种 2 配额 (5×2=10), 新物种 3-4 配额 (3物种 × 3-4 ≈ 10)
    # sideways: 旧物种 2 配额 (5×2=10), 新物种 3-4 配额 (3物种 × 3-4 ≈ 10)

    # 简化: 按 regime_weight 反比分quota
    # 先计算每日每 (regime, species_class) 的物种数
    sp_class_map = top20_df.select(["species_id", "species_class"]).unique()
    n_species_old = (sp_class_map["species_class"] == "old").sum()
    n_species_new = (sp_class_map["species_class"] == "new").sum()

    # 计算每物种配额 (按 regime)
    def _compute_quota(regime: str, species_class: str, n_old: int, n_new: int) -> int:
        cfg = REGIME_SPECIES_WEIGHTS.get(regime, REGIME_SPECIES_WEIGHTS["sideways"])
        if species_class == "old":
            w = cfg["old_weight"]
            n = max(n_old, 1)
        else:
            w = cfg["new_weight"]
            n = max(n_new, 1)
        # 总 20 个配额, 按 w 在 old/new 间分
        total = 20
        quota = max(int(round(total * w / n)), 1)
        return quota

    # 每行添加配额
    quotas = []
    for r in top20_df.select(["species_id", "species_class"]).unique().iter_rows(named=True):
        sp_id = r["species_id"]
        sc = r["species_class"]
        # 默认 sideways quota
        q = _compute_quota("sideways", sc, n_species_old, n_species_new)
        quotas.append({"species_id": sp_id, "quota": q})

    quota_df = pl.DataFrame(quotas)

    # join quota 到 top20_df
    candidates = top20_df.join(quota_df, on="species_id", how="left")

    # 每物种每日取 top `quota`
    candidates = candidates.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over(["date", "species_id"]).alias("sp_rank")
    ).filter(pl.col("sp_rank") <= pl.col("quota"))

    # 同一股票被多物种选中, 保留 norm_score 最高的
    candidates = candidates.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over(["date", "symbol"]).alias("_sym_rank")
    ).filter(pl.col("_sym_rank") == 1).drop("_sym_rank")

    # 取 top_n
    final = candidates.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over("date").alias("final_rank")
    ).filter(pl.col("final_rank") <= top_n)

    # 补足
    selected_keys = final.select(["date", "symbol"]).unique()
    pool = top20_df.join(
        selected_keys, on=["date", "symbol"], how="anti"
    ).sort(["date", "norm_score"], descending=[False, True])

    n_have = final.group_by("date").len().rename({"len": "n_have"})
    needed_map = n_have.with_columns((top_n - pl.col("n_have")).alias("n_need")).filter(pl.col("n_need") > 0)

    pool = pool.with_columns(
        pl.col("norm_score").rank(method="ordinal", descending=True).over("date").alias("_pool_rank")
    )
    pool = pool.join(needed_map.select(["date", "n_need"]), on="date", how="inner")
    pool = pool.join(n_have, on="date", how="left")
    supplement = pool.filter(pl.col("_pool_rank") <= pl.col("n_need"))

    supplement = supplement.with_columns(
        (pl.col("n_have") + pl.col("_pool_rank")).alias("final_rank")
    ).drop(["n_need", "_pool_rank", "n_have"])

    final_cols = ["date", "final_rank", "species_id", "symbol",
                  "species_score", "norm_score", "regime"]
    final = final.select([c for c in final_cols if c in final.columns])
    supplement = supplement.select([c for c in final_cols if c in supplement.columns])
    final_all = pl.concat([final, supplement], how="diagonal_relaxed").sort(["date", "final_rank"])

    return final_all


# ============== 数据加载 ==============

def load_data_for_period(start_date: date, end_date: date,
                          warmup_days: int = 200) -> pl.DataFrame:
    """加载指定时间段的日线 CS + 60min EOD + 收盘价 + 前向收益"""
    print(f"    加载日线 CS (含 18 扩展因子)...")
    daily_cs = load_daily_cs(start_date, end_date, EXTENDED_FACTORS, warmup_days=warmup_days)

    print(f"    加载 60min EOD CS (含 18 扩展因子)...")
    min60_eod = load_min60_eod(start_date, end_date, EXTENDED_FACTORS, warmup_days=warmup_days)

    print(f"    加载收盘价 + 前向收益...")
    closes = load_close_prices(start_date, end_date)

    df = closes.select(["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
                       + [f"_rr_{n}d" for n in IC_PERIODS])
    df = df.join(daily_cs, on=["date", "symbol"], how="inner")
    df = df.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    return df


def add_quantiles_for_factors(df: pl.DataFrame) -> pl.DataFrame:
    """为所有扩展因子添加日线 + 60min rolling 分位列"""
    for factor in EXTENDED_FACTORS:
        df = add_daily_quantiles(df, factor)
        df = add_min60_quantiles(df, factor)
    return df


def add_index_features_to_df(df: pl.DataFrame, start_date: date, end_date: date) -> pl.DataFrame:
    """为 df 添加 3 个指数的特征列 + 分位列 (用于测试期 index combo mask)"""
    for idx_key in INDEX_FILES:
        idx_df = load_index_ohlcv(idx_key, start_date - timedelta(days=300), end_date)
        if idx_df.is_empty():
            continue
        idx_df = compute_index_features(idx_df)
        for feat in INDEX_FEATURES:
            idx_df = add_index_quantiles(idx_df, feat)

        # 重命名, 加 idx_key 前缀以避免冲突
        rename_map = {}
        for feat in INDEX_FEATURES:
            rename_map[feat] = f"idx_{idx_key}_{feat}"
        for c in idx_df.columns:
            if c.startswith("_idx_"):
                # _idx_p10_ret_5d → _idx_{idx_key}_p10_ret_5d
                feat_part = c[5:]  # 去掉 _idx_
                rename_map[c] = f"_idx_{idx_key}_{feat_part}"
        idx_df = idx_df.rename(rename_map)

        # 只保留 date + idx_{idx_key}_* + _idx_{idx_key}_* 列, 避免与 df 或其他指数冲突
        keep_cols = ["date"] + [c for c in idx_df.columns
                                if c.startswith(f"idx_{idx_key}_")
                                or c.startswith(f"_idx_{idx_key}_")]
        idx_df = idx_df.select(keep_cols)

        # join
        df = df.join(idx_df, on="date", how="left")

    return df


# ============== 单窗口处理 ==============

def process_window(window: dict) -> dict:
    """处理单个 walkforward 窗口"""
    win_id = window["id"]
    train_start, train_end = window["train"]
    test_start, test_end = window["test"]

    print(f"\n{'='*70}")
    print(f" Window {win_id}")
    print(f"  Train: {train_start} ~ {train_end}")
    print(f"  Test:  {test_start} ~ {test_end}")
    print(f"{'='*70}")

    # ===== Phase A: 训练期 =====
    print(f"\n  [Phase A] 训练期: 发现有效 combo + 构建物种")
    t0 = time.time()

    print(f"  加载训练期数据 (warmup 200日, 18 扩展因子)...")
    df_train = load_data_for_period(train_start, train_end, warmup_days=200)
    print(f"    训练期数据: {len(df_train)} 行")

    print(f"  添加 rolling 分位 (18 因子)...")
    df_train = add_quantiles_for_factors(df_train)

    # A1: 旧 CS 跨周期 combo
    print(f"  探索旧 CS combo (5 因子, 908 候选)...")
    t_old = time.time()
    old_combos = explore_old_combos_for_training(df_train)
    print(f"    旧 combo 筛选: {len(old_combos)} 个 ({time.time()-t_old:.1f}s)")

    # A2: 新 index combo (numpy per-date 优化)
    print(f"  探索 index combo (18 因子 × 3 指数 × 6 特征, per-date 优化)...")
    t_idx = time.time()
    index_combos = explore_index_combos_for_training(df_train, train_start, train_end)
    print(f"    index combo 筛选: {len(index_combos)} 个 ({time.time()-t_idx:.1f}s)")

    # 释放训练期数据
    del df_train
    gc.collect()

    # A3: 构建物种映射 (旧 5 + 新 5)
    print(f"  分类到物种 (旧 5 + 新 5)...")
    species_event_map = build_all_species_event_map(old_combos, index_combos)
    n_species = species_event_map["species_id"].n_unique() if not species_event_map.is_empty() else 0
    n_old = len(species_event_map.filter(pl.col("species_class") == "old")) if not species_event_map.is_empty() else 0
    n_new = len(species_event_map.filter(pl.col("species_class") == "new")) if not species_event_map.is_empty() else 0
    print(f"    物种映射: {len(species_event_map)} 条, {n_species} 个物种 (旧: {n_old}, 新: {n_new})")

    if not species_event_map.is_empty():
        sp_stats = species_event_map.group_by(["species_id", "species_class"]).agg(
            pl.len().alias("n_events"),
            pl.col("fused_ic").mean().alias("avg_ic"),
        ).sort(["species_class", "species_id"])
        print(f"    物种分布:")
        print(sp_stats)

    train_elapsed = time.time() - t0
    print(f"  训练期耗时: {train_elapsed:.1f}s")

    # ===== Phase B: 测试期 =====
    print(f"\n  [Phase B] 测试期: 应用物种 + regime 切换 + 选股 + 回测")
    t0 = time.time()

    if species_event_map.is_empty():
        print(f"  ⚠ 无有效物种, 跳过测试期")
        return {
            "window_id": win_id,
            "train_start": train_start, "train_end": train_end,
            "test_start": test_start, "test_end": test_end,
            "n_old_combos": 0, "n_index_combos": 0, "n_species": 0,
            "test_result": None, "test_top20": pl.DataFrame(),
        }

    print(f"  加载测试期数据 (warmup 200日, 18 扩展因子)...")
    df_test = load_data_for_period(test_start, test_end, warmup_days=200)
    print(f"    测试期数据: {len(df_test)} 行")

    print(f"  添加 rolling 分位 (18 因子)...")
    df_test = add_quantiles_for_factors(df_test)

    print(f"  添加指数特征 + 分位...")
    df_test = add_index_features_to_df(df_test, test_start, test_end)

    print(f"  检测 regime (HS300)...")
    regime_df = detect_regime_for_dates(test_start, test_end)
    if not regime_df.is_empty():
        regime_counts = regime_df.group_by("regime").len().sort("len", descending=True)
        print(f"    regime 分布:")
        print(regime_counts)

    print(f"  应用物种 + regime 切换 + 计算 top20...")
    final_top20 = apply_species_with_regime(df_test, species_event_map, regime_df)
    print(f"    测试期 top20: {len(final_top20)} 行")

    del df_test
    gc.collect()

    if final_top20.is_empty():
        print(f"  ⚠ 测试期无 top20, 跳过回测")
        return {
            "window_id": win_id,
            "train_start": train_start, "train_end": train_end,
            "test_start": test_start, "test_end": test_end,
            "n_old_combos": len(old_combos), "n_index_combos": len(index_combos),
            "n_species": n_species,
            "test_result": None, "test_top20": pl.DataFrame(),
        }

    final_top20 = final_top20.with_columns(pl.lit(win_id).alias("window_id"))

    # 回测
    print(f"  回测测试期 top20...")
    closes_test = load_close_prices(test_start, test_end)
    test_result = backtest_top20(final_top20, closes_test, label=f"window_{win_id}")
    baseline_result = backtest_baseline(closes_test, final_top20)

    print(f"    测试期 Top20: T+1={test_result['avg_1d']*100:.3f}% T+5={test_result['avg_5d']*100:.3f}% Sharpe={test_result['sharpe']:.2f}")
    print(f"    基准:         T+1={baseline_result['avg_1d']*100:.3f}% T+5={baseline_result['avg_5d']*100:.3f}% Sharpe={baseline_result['sharpe']:.2f}")
    excess_1d = test_result['avg_1d'] - baseline_result['avg_1d']
    excess_5d = test_result['avg_5d'] - baseline_result['avg_5d']
    print(f"    超额:         T+1={excess_1d*100:+.3f}% T+5={excess_5d*100:+.3f}%")

    # regime 分桶分析
    if "regime" in final_top20.columns:
        regime_analysis = final_top20.group_by("regime").agg([
            pl.len().alias("n_picks"),
            pl.col("symbol").n_unique().alias("n_unique_stocks"),
        ]).sort("n_picks", descending=True)
        print(f"    regime 选股分布:")
        print(regime_analysis)

    test_elapsed = time.time() - t0
    print(f"  测试期耗时: {test_elapsed:.1f}s")

    return {
        "window_id": win_id,
        "train_start": train_start, "train_end": train_end,
        "test_start": test_start, "test_end": test_end,
        "n_old_combos": len(old_combos), "n_index_combos": len(index_combos),
        "n_species": n_species,
        "test_result": test_result,
        "baseline_result": baseline_result,
        "test_top20": final_top20,
    }


# ============== 窗口级缓存 (断点续跑支持) ==============
WINDOW_CACHE_DIR = OUTPUT_DIR / "walkforward_ext_cache"


def _get_available_mem_gb():
    """读取 /proc/meminfo 获取可用内存 (GB)"""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return -1.0


def save_window_result(result):
    """保存单个窗口结果到磁盘 (断点续跑支持)"""
    PathGuard.ensure_dir(WINDOW_CACHE_DIR)
    win_id = result["window_id"]

    # 保存 top20
    if not result["test_top20"].is_empty():
        top20_path = WINDOW_CACHE_DIR / f"w{win_id}_top20.parquet"
        result["test_top20"].write_parquet(str(top20_path))

    # 保存 daily_ret_df
    if result["test_result"] is not None and "daily_ret_df" in result["test_result"]:
        ret_path = WINDOW_CACHE_DIR / f"w{win_id}_dailyret.parquet"
        result["test_result"]["daily_ret_df"].write_parquet(str(ret_path))

    # 保存元数据 (标量字段)
    tr = result["test_result"]
    meta = {
        "window_id": win_id,
        "train_start": str(result["train_start"]),
        "train_end": str(result["train_end"]),
        "test_start": str(result["test_start"]),
        "test_end": str(result["test_end"]),
        "n_old_combos": result["n_old_combos"],
        "n_index_combos": result["n_index_combos"],
        "n_species": result["n_species"],
        "test_result": {k: v for k, v in tr.items() if k != "daily_ret_df"} if tr else None,
        "baseline_result": result["baseline_result"],
    }
    meta_path = WINDOW_CACHE_DIR / f"w{win_id}_meta.json"
    PathGuard.write_bytes(meta_path, json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
    print(f"  ✓ 窗口 {win_id} 结果已缓存")


def load_window_result(win_id):
    """从磁盘加载单个窗口结果"""
    meta_path = WINDOW_CACHE_DIR / f"w{win_id}_meta.json"
    if not meta_path.exists():
        return None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    result = {
        "window_id": meta["window_id"],
        "train_start": date.fromisoformat(meta["train_start"]),
        "train_end": date.fromisoformat(meta["train_end"]),
        "test_start": date.fromisoformat(meta["test_start"]),
        "test_end": date.fromisoformat(meta["test_end"]),
        "n_old_combos": meta["n_old_combos"],
        "n_index_combos": meta["n_index_combos"],
        "n_species": meta["n_species"],
        "test_result": meta["test_result"],
        "baseline_result": meta["baseline_result"],
        "test_top20": pl.DataFrame(),
    }

    # 加载 top20
    top20_path = WINDOW_CACHE_DIR / f"w{win_id}_top20.parquet"
    if top20_path.exists():
        result["test_top20"] = pl.read_parquet(str(top20_path))

    # 加载 daily_ret_df
    if result["test_result"] is not None:
        ret_path = WINDOW_CACHE_DIR / f"w{win_id}_dailyret.parquet"
        if ret_path.exists():
            result["test_result"]["daily_ret_df"] = pl.read_parquet(str(ret_path))

    return result


def is_window_completed(win_id):
    """检查窗口是否已完成 (有 meta 文件)"""
    return (WINDOW_CACHE_DIR / f"w{win_id}_meta.json").exists()


# ============== 主流程 ==============

def main():
    t0 = time.time()

    # 解析命令行参数
    resume_mode = "--resume" in sys.argv
    only_window = None
    for arg in sys.argv[1:]:
        if arg.startswith("--only-window="):
            only_window = int(arg.split("=")[1])

    print(f"\n{'='*70}")
    print(f" MP-Native Phase 11: 扩展物种 + Regime 检测 + 2022-2026 Walkforward")
    print(f"{'='*70}")
    print(f" 窗口数: {len(WALKFORWARD_WINDOWS)}")
    if resume_mode:
        print(f" 模式: 断点续跑 (--resume)")
    if only_window is not None:
        print(f" 模式: 只运行窗口 {only_window} (--only-window={only_window})")
    print(f" 旧物种 (5): {list(CROSS_SPECIES_DEFINITIONS.keys())}")
    print(f" 新 index 物种 (5): {list(INDEX_SPECIES_DEFINITIONS.keys())}")
    print(f" 扩展因子 ({len(EXTENDED_FACTORS)}): {EXTENDED_FACTORS}")
    print(f" Regime 策略:")
    for r, cfg in REGIME_SPECIES_WEIGHTS.items():
        print(f"   {r:<10}: old={cfg['old_weight']:.2f}, new={cfg['new_weight']:.2f}, "
              f"new_species={cfg['new_species']}")

    all_results = []
    all_top20 = []
    for window in WALKFORWARD_WINDOWS:
        win_id = window["id"]

        # 断点续跑: 跳过已完成窗口
        if (resume_mode or only_window is not None) and is_window_completed(win_id):
            print(f"\n  [W{win_id}] 已缓存, 跳过运行")
            result = load_window_result(win_id)
            if result is not None:
                all_results.append(result)
                if not result["test_top20"].is_empty():
                    all_top20.append(result["test_top20"])
            continue

        # --only-window 模式: 跳过非目标窗口 (但不加载)
        if only_window is not None and win_id != only_window:
            continue

        result = process_window(window)
        all_results.append(result)
        if not result["test_top20"].is_empty():
            all_top20.append(result["test_top20"])

        # 保存窗口结果 (断点续跑支持)
        save_window_result(result)

        # 释放内存 (防止 OOM)
        gc.collect()
        print(f"  [内存] gc 完成, 可用内存: {_get_available_mem_gb():.1f}G")

    # 汇总
    print(f"\n{'='*70}")
    print(f" 汇总所有窗口")
    print(f"{'='*70}")

    if not all_top20:
        print("  ✗ 无有效测试期 top20")
        return

    combined_top20 = pl.concat(all_top20, how="diagonal_relaxed")
    print(f"  合并 top20: {len(combined_top20)} 行")
    print(f"  覆盖: {combined_top20['date'].min()} ~ {combined_top20['date'].max()}")

    # 整体回测
    print(f"\n  整体回测 (所有测试期合并):")
    overall_start = combined_top20["date"].min()
    overall_end = combined_top20["date"].max()
    closes_all = load_close_prices(overall_start, overall_end)
    overall_result = backtest_top20(combined_top20, closes_all, label="walkforward_ext_overall")
    baseline_overall = backtest_baseline(closes_all, combined_top20)

    print(f"    交易日: {overall_result['n_days']}")
    print(f"    Walkforward Top20: T+1={overall_result['avg_1d']*100:.3f}% T+3={overall_result['avg_3d']*100:.3f}% T+5={overall_result['avg_5d']*100:.3f}%")
    print(f"    累计: T+1={overall_result['cum_ret_1d']*100-100:.1f}% T+5={overall_result['cum_ret_5d']*100-100:.1f}%")
    print(f"    Sharpe: {overall_result['sharpe']:.2f}  最大回撤: {overall_result['max_drawdown']*100:.1f}%")
    print(f"    基准:         T+1={baseline_overall['avg_1d']*100:.3f}% T+5={baseline_overall['avg_5d']*100:.3f}% Sharpe={baseline_overall['sharpe']:.2f}")
    excess_1d = overall_result['avg_1d'] - baseline_overall['avg_1d']
    excess_3d = overall_result['avg_3d'] - baseline_overall['avg_3d']
    excess_5d = overall_result['avg_5d'] - baseline_overall['avg_5d']
    print(f"    超额:         T+1={excess_1d*100:+.3f}% T+3={excess_3d*100:+.3f}% T+5={excess_5d*100:+.3f}%")

    # 每窗口稳定性
    print(f"\n  每窗口超额收益稳定性:")
    print(f"    {'window':<8} {'test_period':<25} {'n_old':>6} {'n_idx':>6} {'n_sp':>5} {'T+1':>8} {'T+5':>8} {'exT+1':>8} {'exT+5':>8} {'sharpe':>7}")
    print(f"    {'-'*8} {'-'*25} {'-'*6} {'-'*6} {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*7}")
    for r in all_results:
        if r["test_result"] is None:
            print(f"    W{r['window_id']:<7} {str(r['test_start'])[:10]}~{str(r['test_end'])[:10]:<14} {r['n_old_combos']:>6} {r['n_index_combos']:>6} {r['n_species']:>5} (无数据)")
            continue
        tr = r["test_result"]
        br = r["baseline_result"]
        ex1 = tr['avg_1d'] - br['avg_1d']
        ex5 = tr['avg_5d'] - br['avg_5d']
        test_period = f"{str(r['test_start'])[:10]}~{str(r['test_end'])[:10]}"
        print(f"    W{r['window_id']:<7} {test_period:<25} {r['n_old_combos']:>6} {r['n_index_combos']:>6} {r['n_species']:>5} {tr['avg_1d']*100:>7.3f}% {tr['avg_5d']*100:>7.3f}% {ex1*100:>+7.3f}% {ex5*100:>+7.3f}% {tr['sharpe']:>7.2f}")

    # 保存结果
    print(f"\n{'='*70}")
    print(f" 保存结果")
    print(f"{'='*70}")

    daily_rets = []
    for r in all_results:
        if r["test_result"] is not None:
            df_ret = r["test_result"]["daily_ret_df"].with_columns(
                pl.lit(r["window_id"]).alias("window_id")
            )
            daily_rets.append(df_ret)

    if daily_rets:
        all_ret_df = pl.concat(daily_rets, how="diagonal_relaxed")
        ret_path = OUTPUT_DIR / "walkforward_ext_results.parquet"
        all_ret_df.write_parquet(str(ret_path))
        print(f"  每日收益: {ret_path} ({len(all_ret_df)} 行)")

    top20_path = OUTPUT_DIR / "walkforward_ext_top20.parquet"
    combined_top20.write_parquet(str(top20_path))
    print(f"  Top20: {top20_path} ({len(combined_top20)} 行)")

    # 报告
    report_path = OUTPUT_DIR / "walkforward_ext_summary.txt"
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append(" MP-Native Phase 11: 扩展物种 + Regime 检测 Walkforward 报告")
    report_lines.append("=" * 70)
    report_lines.append("")
    report_lines.append(f"窗口数: {len(WALKFORWARD_WINDOWS)} (2022-2026)")
    report_lines.append(f"旧物种 (5): {list(CROSS_SPECIES_DEFINITIONS.keys())}")
    report_lines.append(f"新 index 物种 (5): {list(INDEX_SPECIES_DEFINITIONS.keys())}")
    report_lines.append(f"Regime 策略: bull=100%旧, bear=35%旧+65%新, sideways=50%旧+50%新")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 整体 Walkforward 回测")
    report_lines.append("-" * 70)
    report_lines.append(f"  回测区间: {overall_start} ~ {overall_end} ({overall_result['n_days']} 交易日)")
    report_lines.append(f"  Walkforward Top20:")
    report_lines.append(f"    T+1: avg={overall_result['avg_1d']*100:.3f}% win={overall_result['win_1d']*100:.1f}%")
    report_lines.append(f"    T+3: avg={overall_result['avg_3d']*100:.3f}% win={overall_result['win_3d']*100:.1f}%")
    report_lines.append(f"    T+5: avg={overall_result['avg_5d']*100:.3f}% win={overall_result['win_5d']*100:.1f}%")
    report_lines.append(f"    累计: T+1={overall_result['cum_ret_1d']*100-100:.1f}% T+5={overall_result['cum_ret_5d']*100-100:.1f}%")
    report_lines.append(f"    最大回撤: {overall_result['max_drawdown']*100:.1f}%  Sharpe: {overall_result['sharpe']:.2f}")
    report_lines.append(f"  基准 (全市场等权):")
    report_lines.append(f"    T+1: avg={baseline_overall['avg_1d']*100:.3f}%  T+5: avg={baseline_overall['avg_5d']*100:.3f}%")
    report_lines.append(f"    Sharpe: {baseline_overall['sharpe']:.2f}")
    report_lines.append(f"  超额收益:")
    report_lines.append(f"    T+1: {excess_1d*100:+.3f}%")
    report_lines.append(f"    T+3: {excess_3d*100:+.3f}%")
    report_lines.append(f"    T+5: {excess_5d*100:+.3f}%")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 每窗口超额收益稳定性")
    report_lines.append("-" * 70)
    report_lines.append(f"  {'window':<8} {'test_period':<25} {'n_old':>6} {'n_idx':>6} {'n_sp':>5} {'T+1':>8} {'T+5':>8} {'exT+1':>8} {'exT+5':>8} {'sharpe':>7}")
    for r in all_results:
        if r["test_result"] is None:
            report_lines.append(f"  W{r['window_id']:<7} {str(r['test_start'])[:10]}~{str(r['test_end'])[:10]:<14} {r['n_old_combos']:>6} {r['n_index_combos']:>6} {r['n_species']:>5} (无数据)")
            continue
        tr = r["test_result"]
        br = r["baseline_result"]
        ex1 = tr['avg_1d'] - br['avg_1d']
        ex5 = tr['avg_5d'] - br['avg_5d']
        test_period = f"{str(r['test_start'])[:10]}~{str(r['test_end'])[:10]}"
        report_lines.append(f"  W{r['window_id']:<7} {test_period:<25} {r['n_old_combos']:>6} {r['n_index_combos']:>6} {r['n_species']:>5} {tr['avg_1d']*100:>7.3f}% {tr['avg_5d']*100:>7.3f}% {ex1*100:>+7.3f}% {ex5*100:>+7.3f}% {tr['sharpe']:>7.2f}")

    n_positive_t1 = sum(1 for r in all_results if r["test_result"] is not None
                        and (r["test_result"]["avg_1d"] - r["baseline_result"]["avg_1d"]) > 0)
    n_positive_t5 = sum(1 for r in all_results if r["test_result"] is not None
                        and (r["test_result"]["avg_5d"] - r["baseline_result"]["avg_5d"]) > 0)
    n_valid = sum(1 for r in all_results if r["test_result"] is not None)

    report_lines.append("")
    report_lines.append("=" * 70)
    report_lines.append(" 结论")
    report_lines.append("=" * 70)
    report_lines.append(f"  正超额窗口: T+1 {n_positive_t1}/{n_valid}, T+5 {n_positive_t5}/{n_valid}")
    if excess_5d > 0:
        report_lines.append(f"  ✓ Walkforward 整体 T+5 超额收益为正 ({excess_5d*100:.3f}%)")
    else:
        report_lines.append(f"  ✗ Walkforward 整体 T+5 超额收益为负 ({excess_5d*100:.3f}%)")
    if overall_result["sharpe"] > baseline_overall["sharpe"]:
        report_lines.append(f"  ✓ Sharpe 优于基准 ({overall_result['sharpe']:.2f} vs {baseline_overall['sharpe']:.2f})")
    else:
        report_lines.append(f"  ✗ Sharpe 不及基准 ({overall_result['sharpe']:.2f} vs {baseline_overall['sharpe']:.2f})")

    report_text = "\n".join(report_lines) + "\n"
    PathGuard.write_bytes(report_path, report_text.encode("utf-8"))
    print(f"  报告: {report_path}")

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")


if __name__ == "__main__":
    main()
