"""MP-Native Phase 10: 扩展 combo 探索空间

用户要求: "用更因子（不止 5 个试点）扩展 combo 探索空间, 比如与 index 和 concept 指数的因子进行 combo"

三部分扩展:
  Part A: 扩展 CS 因子 (5 → 18 因子, 覆盖全部 10 因子组)
    - 原试点: rsi1, macd, k, vol, cci (5)
    - 新增:   dif, dea, d, j, bb, band_width, adx, pdi, mdi, mavol5, mavol35, adtm, rsi2 (13)
    - combo 类型: A(同因子跨周期) + B(跨因子跨周期) + C(临界共振)
    - 预计 combo 数: 18×36 + C(18,2)×2×36 + 18×4 = 648 + 11016 + 72 = 11736

  Part B: Index 因子 combo (指数技术特征 × 个股因子状态)
    - 指数: 沪深300, 创业板指, 上证综指
    - 特征: ret_5d, ret_20d, vol_20d, rsi_14, above_ma5, above_ma20, advance_ratio
    - combo 类型: D(个股日线因子 × 指数日线特征) + E(个股60min因子 × 指数日线特征)
    - 预计 combo 数: 18因子 × 6状态 × 7特征 × 6状态 × 3指数 ≈ 6804

  Part C: Concept 因子 combo (行业板块技术特征 × 个股因子状态)
    - 板块: 127 个行业板块, 每股映射到所属行业
    - 特征: ret_5d, ret_20d, vol_20d, rsi_14, above_ma5, above_ma20
    - combo 类型: F(个股日线因子 × 行业板块日线特征)
    - 预计 combo 数: 18因子 × 6状态 × 6特征 × 6状态 = 3888

IC 计算优化:
  对于二值 mask, Pearson IC 可简化为:
    IC = sqrt(na/(n-na)) * (mean_rr_active - mean_rr) / std_rr
  其中 na=活跃数, mean_rr_active=活跃行平均收益rank, mean_rr=全市场平均收益rank
  这避免了逐 combo 的 rank 计算, 速度提升 ~10x

输出:
  - extended_combo_ic.parquet: 全量 IC 结果
  - extended_combo_screened.parquet: 筛选后有效 combo
  - extended_combo_report.txt: 文本报告

用法:
  python3 sandbox/experiments/mp_native/10_extended_combo_exploration.py [--part a|b|c|all]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
import math
import argparse
from datetime import date, timedelta, datetime, time as dtime
from itertools import combinations
from pathlib import Path
from typing import Optional

import polars as pl
import numpy as np

# 复用 Phase 6 的数据加载和状态掩码函数
from sandbox.experiments.mp_native.cross_period_combo_06_ref import (
    load_daily_cs, load_min60_eod, load_close_prices,
    add_daily_quantiles, add_min60_quantiles,
    daily_state_mask, min60_state_mask,
    STATE_TYPES, Z_P10, Z_P30, Z_P70, Z_P90,
    ROLL_WINDOW_D, ROLL_WINDOW_M,
    IC_PERIODS, MIN_SAMPLE_COUNT, MIN_ACTIVE_PER_DAY,
    OUTPUT_DIR, CS_DAILY_DIR, CS_MIN60_DIR,
)

# ============== 扩展因子配置 ==============

# Part A: 18 个扩展因子 (覆盖全部 10 因子组)
EXTENDED_FACTORS = [
    # 原试点 (5)
    "rsi1", "macd", "k", "vol", "cci",
    # MACD 完成 (2)
    "dif", "dea",
    # KDJ 完成 (2)
    "d", "j",
    # BOLL (2)
    "bb", "band_width",
    # DMI (3)
    "adx", "pdi", "mdi",
    # VOL 完成 (2)
    "mavol5", "mavol35",
    # ADTM (1)
    "adtm",
    # RSI 多周期 (1)
    "rsi2",
]

# Part B: Index 配置
INDEX_DIR = Path("/home/falltree/tdxraw/index_daily")
INDEX_FILES = {
    "hs300": "SH#000300.txt",    # 沪深300
    "szcz": "SZ#399006.txt",      # 创业板指
    "szzz": "SH#999999.txt",      # 上证综指
}
INDEX_FEATURES = ["ret_5d", "ret_20d", "vol_20d", "rsi_14", "above_ma5", "above_ma20"]

# Part C: Concept (行业板块) 配置
CONCEPT_MAP_FILE = Path("/home/falltree/tdxraw/bk/行业板块.txt")
CONCEPT_KLINE_DIR = Path("/home/falltree/tdxraw/industry")
CONCEPT_FEATURES = ["ret_5d", "ret_20d", "vol_20d", "rsi_14", "above_ma5", "above_ma20"]

# IC 筛选条件 (与 Phase 6 一致)
IC_THRESHOLD = 0.003
STABILITY_THRESHOLD = 0.45
SUPPORT_MIN = 30

# 批处理大小
BATCH_SIZE = 50


# ============== 优化 IC 计算 (二值 mask 公式) ==============

def precompute_daily_rr(df: pl.DataFrame) -> pl.DataFrame:
    """预计算每日 forward return rank

    为每个 IC period 计算 _rr_{n}d = fwd_ret_{n}d 在 date 内的 rank (归一化到 [0,1])
    以及每日统计量 n, mean_rr, std_rr
    """
    exprs = []
    for n in IC_PERIODS:
        c = pl.col(f"fwd_ret_{n}d")
        exprs.append(
            (c.rank(method="average").over("date") / pl.len().over("date"))
            .cast(pl.Float32).alias(f"_rr_{n}d")
        )
    df = df.with_columns(exprs)
    return df


def compute_daily_stats(df: pl.DataFrame) -> dict:
    """预计算每日统计量: n, mean_rr, var_rr for each IC period"""
    stats = {}
    for n in IC_PERIODS:
        rr_col = f"_rr_{n}d"
        daily = df.filter(pl.col(rr_col).is_not_null()).group_by("date").agg([
            pl.len().alias("n"),
            pl.col(rr_col).mean().alias("mean_rr"),
            pl.col(rr_col).var().alias("var_rr"),
        ])
        stats[n] = daily
    return stats


def compute_ic_binary_fast(df: pl.DataFrame, mask_expr: pl.Expr,
                           daily_stats: dict) -> Optional[dict]:
    """优化的 IC 计算 — 利用二值 mask 的 Pearson IC 简化公式

    IC = sqrt(na/(n-na)) * (mean_rr_active - mean_rr) / std_rr

    与原版 03_combo_genome_discovery.py 保持一致的聚合逻辑:
      - fused_ic = 0.3*t1 + 0.5*t3 + 0.2*t5 (加权融合)
      - stability = T+3 月度 IC 正比例 (fraction of positive monthly ICs)
      - support = 总活跃行数 (before filtering)
    """
    # 计算 mask
    work = df.with_columns(mask_expr.cast(pl.Int8).alias("_ev"))
    n_total = int(work["_ev"].sum())
    if n_total < MIN_SAMPLE_COUNT:
        return None

    # 融合权重 (与 03_combo_genome_discovery.py 一致)
    FUSION_WEIGHTS = {"t1": 0.3, "t3": 0.5, "t5": 0.2}

    period_ics = {}
    monthly_data = {}

    for n in IC_PERIODS:
        rr_col = f"_rr_{n}d"

        # 每日: na (活跃数), sum_rr_active (活跃行 rr 之和)
        daily = work.filter(pl.col(rr_col).is_not_null()).group_by("date").agg([
            pl.len().alias("n"),
            pl.col("_ev").sum().alias("na"),
            (pl.col("_ev") * pl.col(rr_col)).sum().alias("sum_rr_active"),
        ])

        # join 预计算的 mean_rr, var_rr
        daily = daily.join(daily_stats[n], on="date", how="inner")

        # 过滤 (与原版一致): na >= MIN_ACTIVE_PER_DAY, n >= 10, var_rr > 1e-8
        daily = daily.filter(
            (pl.col("na") >= MIN_ACTIVE_PER_DAY)
            & (pl.col("n") >= 10)
            & (pl.col("var_rr") > 1e-8)
        )

        if daily.is_empty():
            period_ics[n] = 0.0
            monthly_data[n] = []
            continue

        # 计算 IC
        daily = daily.with_columns([
            (pl.col("sum_rr_active") / pl.col("na")).alias("mean_rr_active"),
        ]).with_columns([
            (
                (pl.col("na") / (pl.col("n") - pl.col("na"))).sqrt()
                * (pl.col("mean_rr_active") - pl.col("mean_rr"))
                / pl.col("var_rr").sqrt()
            ).alias("dic")
        ])

        period_ics[n] = float(daily["dic"].mean())

        # 月度 IC (与原版一致: 按年月分组求均值)
        monthly = daily.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("ym")
        ).group_by("ym").agg(pl.col("dic").mean().alias("mic"))
        monthly_data[n] = monthly["mic"].to_list()

    # 融合 IC = 0.3*t1 + 0.5*t3 + 0.2*t5
    fused = (
        FUSION_WEIGHTS["t1"] * period_ics[IC_PERIODS[0]]
        + FUSION_WEIGHTS["t3"] * period_ics[IC_PERIODS[1]]
        + FUSION_WEIGHTS["t5"] * period_ics[IC_PERIODS[2]]
    )

    # stability = T+3 月度 IC 正比例
    t3_monthly = monthly_data.get(IC_PERIODS[1], [])
    stability = sum(1 for x in t3_monthly if x > 0) / len(t3_monthly) if t3_monthly else 0.0
    monthly_mean = sum(t3_monthly) / len(t3_monthly) if t3_monthly else 0.0

    return {
        "fused_ic": float(fused),
        "ic_t1": float(period_ics[IC_PERIODS[0]]),
        "ic_t3": float(period_ics[IC_PERIODS[1]]),
        "ic_t5": float(period_ics[IC_PERIODS[2]]),
        "monthly_mean_ic": float(monthly_mean),
        "stability": float(stability),
        "support": n_total,
        "n_months": len(t3_monthly),
    }


# ============== 优化 IC 计算 (numpy 向量化) ==============

def precompute_state_arrays(df: pl.DataFrame, factors: list) -> dict:
    """预计算所有因子状态的 boolean numpy 数组

    为每个因子的每个日线/60min状态生成一个 boolean 列, 并提取为 numpy 数组。
    返回: {col_name: numpy_array}
      col_name 格式: _ds_{factor}_{state} (日线), _ms_{factor}_{state} (60min)
    """
    n_factors = len(factors)
    n_states = len(STATE_TYPES)
    total = n_factors * n_states * 2
    print(f"  预计算状态数组 ({n_factors}因子 × {n_states}状态 × 2周期 = {total})")
    arrays = {}
    t0 = time.time()

    # 批量添加所有日线状态列
    for factor in factors:
        for state in STATE_TYPES:
            col = f"_ds_{factor}_{state}"
            df = df.with_columns(
                daily_state_mask(factor, state).cast(pl.Boolean).alias(col)
            )
    # 批量添加所有 60min 状态列
    for factor in factors:
        for state in STATE_TYPES:
            col = f"_ms_{factor}_{state}"
            df = df.with_columns(
                min60_state_mask(factor, state).cast(pl.Boolean).alias(col)
            )

    # 提取 numpy 数组
    for factor in factors:
        for state in STATE_TYPES:
            col = f"_ds_{factor}_{state}"
            arrays[col] = df[col].to_numpy()
        for state in STATE_TYPES:
            col = f"_ms_{factor}_{state}"
            arrays[col] = df[col].to_numpy()

    elapsed = time.time() - t0
    print(f"  完成 ({elapsed:.1f}s, {len(arrays)} 个数组)")
    return arrays


def precompute_numpy_stats(df: pl.DataFrame) -> dict:
    """预计算 numpy 格式的每日统计量 (用于向量化 IC 计算)

    要求 df 已按 date 排序。

    返回:
    {
        "date_idx": (N,) int32 — 每行对应的 date index,
        "n_dates": int,
        "month_idx_per_date": (n_dates,) int32,
        "n_months": int,
        "periods": {
            n: {
                "rr": (N,) float64,
                "valid": (N,) bool,
                "n_per_date": (n_dates,) int32,
                "mean_rr_per_date": (n_dates,) float64,
                "var_rr_per_date": (n_dates,) float64 (sample variance, ddof=1),
            }
        }
    }
    """
    n_rows = len(df)
    dates = df["date"].to_numpy()

    # Date boundaries
    date_changes = np.where(dates[:-1] != dates[1:])[0] + 1
    date_starts = np.concatenate([[0], date_changes])
    date_ends = np.concatenate([date_changes, [n_rows]])
    unique_dates = dates[date_starts]
    n_dates = len(unique_dates)

    # date_idx: for each row, its date index
    date_idx = np.repeat(np.arange(n_dates), date_ends - date_starts).astype(np.int32)

    # Month index per date
    months = np.array([
        (d.strftime("%Y-%m") if hasattr(d, 'strftime') else str(d)[:7])
        for d in unique_dates
    ])
    unique_months, month_idx_per_date = np.unique(months, return_inverse=True)
    month_idx_per_date = month_idx_per_date.astype(np.int32)
    n_months = len(unique_months)

    # Per-IC-period stats
    periods = {}
    for n in IC_PERIODS:
        rr_col = f"_rr_{n}d"
        rr = df[rr_col].to_numpy().astype(np.float64)
        valid = ~np.isnan(rr)

        # n_per_date: count of non-null rr per date
        n_per_date = np.bincount(
            date_idx, weights=valid.astype(np.int32), minlength=n_dates
        ).astype(np.int32)

        # sum_rr and sum_rr2 per date
        rr_safe = np.where(valid, rr, 0.0)
        sum_rr = np.bincount(date_idx, weights=rr_safe, minlength=n_dates)
        rr2_safe = np.where(valid, rr ** 2, 0.0)
        sum_rr2 = np.bincount(date_idx, weights=rr2_safe, minlength=n_dates)

        # mean_rr per date
        mean_rr = np.where(n_per_date > 0, sum_rr / n_per_date, 0.0)

        # var_rr per date (sample variance, ddof=1, matching polars .var())
        var_pop = np.where(
            n_per_date > 0,
            sum_rr2 / np.maximum(n_per_date, 1) - mean_rr ** 2,
            0.0
        )
        var_pop = np.maximum(var_pop, 0.0)  # numerical stability
        var_rr = np.where(
            n_per_date > 1,
            var_pop * n_per_date / (n_per_date - 1),
            0.0
        )

        periods[n] = {
            "rr": rr,
            "valid": valid,
            "n_per_date": n_per_date,
            "mean_rr_per_date": mean_rr,
            "var_rr_per_date": var_rr,
        }

    return {
        "date_idx": date_idx,
        "n_dates": n_dates,
        "month_idx_per_date": month_idx_per_date,
        "n_months": n_months,
        "periods": periods,
    }


def compute_ic_numpy(mask: np.ndarray, np_stats: dict) -> Optional[dict]:
    """numpy 向量化 IC 计算 (匹配 compute_ic_binary_fast 的逻辑)

    IC = sqrt(na/(n-na)) * (mean_rr_active - mean_rr) / sqrt(var_rr)
    fused_ic = 0.3*t1 + 0.5*t3 + 0.2*t5
    stability = T+3 月度 IC 正比例

    Args:
        mask: (N,) boolean numpy array
        np_stats: precompute_numpy_stats 的输出
    """
    date_idx = np_stats["date_idx"]
    n_dates = np_stats["n_dates"]
    month_idx = np_stats["month_idx_per_date"]
    n_months = np_stats["n_months"]

    # 总活跃数 (mask=True 的行数, 含 rr=null 的行)
    n_total = int(mask.sum())
    if n_total < MIN_SAMPLE_COUNT:
        return None

    FUSION_WEIGHTS = {"t1": 0.3, "t3": 0.5, "t5": 0.2}
    period_ics = {}
    t3_monthly_ics = []

    mask_int = mask.astype(np.int32)

    for n in IC_PERIODS:
        p = np_stats["periods"][n]
        rr = p["rr"]
        valid = p["valid"]
        n_per_date = p["n_per_date"]
        mean_rr = p["mean_rr_per_date"]
        var_rr = p["var_rr_per_date"]

        # mask & valid (mask=True 且 rr 非 NaN)
        mask_valid = mask & valid
        mask_valid_int = mask_valid.astype(np.int32)

        # na per date: mask_valid 的计数
        na_per_date = np.bincount(
            date_idx, weights=mask_valid_int, minlength=n_dates
        )

        # sum_rr_active per date: sum(mask_valid * rr)
        mask_valid_rr = np.where(mask_valid, rr, 0.0)
        sum_rr_active = np.bincount(
            date_idx, weights=mask_valid_rr, minlength=n_dates
        )

        # mean_rr_active per date
        mean_rr_active = np.where(
            na_per_date > 0,
            sum_rr_active / np.maximum(na_per_date, 1),
            0.0
        )

        # IC per date: sqrt(na/(n-na)) * (mean_rr_active - mean_rr) / sqrt(var_rr)
        n_minus_na = n_per_date - na_per_date
        ratio = np.where(n_minus_na > 0, na_per_date / np.maximum(n_minus_na, 1), 0.0)
        sqrt_ratio = np.sqrt(ratio)
        sqrt_var = np.sqrt(np.maximum(var_rr, 0.0))

        dic = sqrt_ratio * (mean_rr_active - mean_rr) / np.where(
            sqrt_var > 1e-4, sqrt_var, 1.0
        )

        # 过滤: na >= 5, n >= 10, var_rr > 1e-8, n_minus_na > 0
        valid_dates = (
            (na_per_date >= MIN_ACTIVE_PER_DAY)
            & (n_per_date >= 10)
            & (var_rr > 1e-8)
            & (n_minus_na > 0)
        )

        if not valid_dates.any():
            period_ics[n] = 0.0
            if n == IC_PERIODS[1]:  # t3
                t3_monthly_ics = []
            continue

        dic_valid = dic[valid_dates]
        period_ics[n] = float(dic_valid.mean())

        # 月度 IC (t3)
        if n == IC_PERIODS[1]:  # t3
            valid_months = month_idx[valid_dates]
            monthly_sum = np.bincount(
                valid_months, weights=dic_valid, minlength=n_months
            )
            monthly_count = np.bincount(
                valid_months, minlength=n_months
            )
            mask_pos = monthly_count > 0
            t3_monthly_ics = (
                monthly_sum[mask_pos] / monthly_count[mask_pos]
            ).tolist()

    # 融合 IC
    fused = (
        FUSION_WEIGHTS["t1"] * period_ics[IC_PERIODS[0]]
        + FUSION_WEIGHTS["t3"] * period_ics[IC_PERIODS[1]]
        + FUSION_WEIGHTS["t5"] * period_ics[IC_PERIODS[2]]
    )

    # stability = T+3 月度 IC 正比例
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


def compute_ic_from_polars_mask(
    df: pl.DataFrame, mask_expr: pl.Expr, np_stats: dict
) -> Optional[dict]:
    """从 polars mask 表达式计算 IC (混合方式, 用于 Parts B/C)

    先用 polars 计算 mask, 再转为 numpy 调用 compute_ic_numpy。
    要求 df 行顺序与 np_stats 的 date_idx 一致。
    """
    mask = df.select(mask_expr.cast(pl.Boolean).alias("_m"))["_m"].to_numpy()
    return compute_ic_numpy(mask, np_stats)


# ============== Per-date 优化 (Part B 专用) ==============
# 关键洞察: 指数状态掩码是 per-date 的 (同一日期所有个股共享同一指数状态)
# 因此 mask = stock_mask & idx_mask 的 per-date 统计可分解为:
#   combined_na_per_date   = stock_na_per_date   * idx_mask_per_date
#   combined_sum_rr_per_date = stock_sum_rr_per_date * idx_mask_per_date
# 这将 per-combo 复杂度从 O(N=1.7M) 降到 O(n_dates=359), 加速 ~5000x

def precompute_stock_perdate_stats(
    state_arrays: dict, np_stats: dict
) -> dict:
    """预计算每个 stock 状态掩码的 per-date 统计量

    对每个 (factor, state) 的 stock_mask, 预计算:
      - mask_count_per_date: per-date 的 mask=True 行数 (含 rr=NaN, 用于 support)
      - 对每个 IC period n:
          na_per_date:   per-date 的 (mask & valid_n) 行数
          sum_rr_per_date: per-date 的 sum(rr where mask & valid_n)

    Returns:
        {state_key: {"mask_count": (n_dates,) float64,
                     "periods": {n: {"na": (n_dates,) float64,
                                     "sum_rr": (n_dates,) float64}}}}
    """
    date_idx = np_stats["date_idx"]
    n_dates = np_stats["n_dates"]
    n_states = len(state_arrays)
    print(f"    预计算 stock per-date 统计 ({n_states} 个状态掩码)...")
    t0 = time.time()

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

    elapsed = time.time() - t0
    print(f"    完成 ({elapsed:.1f}s, {len(result)} 个状态)")
    return result


def compute_ic_numpy_perdate(
    stock_stats: dict, idx_mask_per_date: np.ndarray, np_stats: dict
) -> Optional[dict]:
    """使用 per-date 预计算统计量计算 IC (Part B 专用, 极速)

    Args:
        stock_stats: precompute_stock_perdate_stats 中某个 state_key 的值
            {"mask_count": (n_dates,), "periods": {n: {"na":..., "sum_rr":...}}}
        idx_mask_per_date: (n_dates,) bool, 指数状态掩码 per date
        np_stats: precompute_numpy_stats 输出

    Returns: 与 compute_ic_numpy 相同格式的 dict, 或 None
    """
    n_dates = np_stats["n_dates"]
    month_idx = np_stats["month_idx_per_date"]
    n_months = np_stats["n_months"]

    idx_factor = idx_mask_per_date.astype(np.float64)

    # n_total = sum over dates of (stock_mask & idx_mask).count()
    n_total = int((stock_stats["mask_count"] * idx_factor).sum())
    if n_total < MIN_SAMPLE_COUNT:
        return None

    FUSION_WEIGHTS = {"t1": 0.3, "t3": 0.5, "t5": 0.2}
    period_ics = {}
    t3_monthly_ics = []

    for n in IC_PERIODS:
        p = np_stats["periods"][n]
        n_per_date = p["n_per_date"]
        mean_rr = p["mean_rr_per_date"]
        var_rr = p["var_rr_per_date"]

        # combined per-date stats: stock × idx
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


# ============== Part A: 扩展 CS 因子 combo ==============

def run_part_a(
    df: pl.DataFrame,
    daily_stats: dict,
    state_arrays: Optional[dict] = None,
    np_stats: Optional[dict] = None,
) -> pl.DataFrame:
    """Part A: 扩展 CS 因子跨周期 combo 探索 (numpy 向量化优化版)"""
    factors = EXTENDED_FACTORS
    print(f"\n{'='*70}")
    print(f" Part A: 扩展 CS 因子跨周期 combo ({len(factors)} 因子)")
    print(f"{'='*70}")

    # 如果没有预计算的状态数组, 使用回退 (慢速) 模式
    use_numpy = state_arrays is not None and np_stats is not None
    if use_numpy:
        print(f"  [模式] numpy 向量化 (预计算状态数组 + bincount IC)")
    else:
        print(f"  [模式] polars 回退 (compute_ic_binary_fast)")

    results = []

    def _process_combo(ic_data, combo_type, fa, fb, sa, sb, sig):
        if ic_data is None:
            return
        ic_data["combo_type"] = combo_type
        ic_data["factor_a"] = fa
        ic_data["factor_b"] = fb
        ic_data["period_a"] = "daily"
        ic_data["period_b"] = "min60_eod"
        ic_data["state_a"] = sa
        ic_data["state_b"] = sb
        ic_data["event_signature"] = sig
        results.append(ic_data)

    # === A. 同因子跨周期 combo ===
    n_a = len(factors) * 36
    print(f"\n  [A] 同因子跨周期: {len(factors)}因子 × 36 = {n_a}")
    t0 = time.time()
    for i, factor in enumerate(factors):
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                if use_numpy:
                    mask = state_arrays[f"_ds_{factor}_{d_state}"] & \
                           state_arrays[f"_ms_{factor}_{m_state}"]
                    ic_data = compute_ic_numpy(mask, np_stats)
                else:
                    mask_expr = daily_state_mask(factor, d_state) & \
                                min60_state_mask(factor, m_state)
                    ic_data = compute_ic_binary_fast(df, mask_expr, daily_stats)
                _process_combo(
                    ic_data, "same_factor_cross_period",
                    factor, factor, d_state, m_state,
                    f"D_{factor}_{d_state}__M_{factor}_{m_state}",
                )
        elapsed = time.time() - t0
        print(f"    [{i+1}/{len(factors)}] {factor} 完成 ({elapsed:.1f}s)")

    # === B. 跨因子跨周期 combo ===
    factor_pairs = list(combinations(factors, 2))
    n_b = len(factor_pairs) * 2 * 36
    print(f"\n  [B] 跨因子跨周期: C({len(factors)},2)×2 × 36 = {n_b}")
    t0 = time.time()
    n_done = 0
    for i, (fa, fb) in enumerate(factor_pairs):
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                if use_numpy:
                    mask = state_arrays[f"_ds_{fa}_{d_state}"] & \
                           state_arrays[f"_ms_{fb}_{m_state}"]
                    ic_data = compute_ic_numpy(mask, np_stats)
                else:
                    mask_expr = daily_state_mask(fa, d_state) & \
                                min60_state_mask(fb, m_state)
                    ic_data = compute_ic_binary_fast(df, mask_expr, daily_stats)
                _process_combo(
                    ic_data, "cross_factor_cross_period",
                    fa, fb, d_state, m_state,
                    f"D_{fa}_{d_state}__M_{fb}_{m_state}",
                )
                n_done += 1
        # 反向
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                if use_numpy:
                    mask = state_arrays[f"_ds_{fb}_{d_state}"] & \
                           state_arrays[f"_ms_{fa}_{m_state}"]
                    ic_data = compute_ic_numpy(mask, np_stats)
                else:
                    mask_expr = daily_state_mask(fb, d_state) & \
                                min60_state_mask(fa, m_state)
                    ic_data = compute_ic_binary_fast(df, mask_expr, daily_stats)
                _process_combo(
                    ic_data, "cross_factor_cross_period",
                    fb, fa, d_state, m_state,
                    f"D_{fb}_{d_state}__M_{fa}_{m_state}",
                )
                n_done += 1
        elapsed = time.time() - t0
        print(f"    [{i+1}/{len(factor_pairs)}] {fa}×{fb} 完成 ({n_done} 累计, {elapsed:.1f}s)")

    # === C. 临界共振 ===
    n_c = len(factors) * 4
    print(f"\n  [C] 临界共振: {len(factors)}因子 × 4 = {n_c}")
    break_states = ["break_up_p30", "break_down_p70"]
    for factor in factors:
        for d_state in break_states:
            for m_state in break_states:
                if use_numpy:
                    mask = state_arrays[f"_ds_{factor}_{d_state}"] & \
                           state_arrays[f"_ms_{factor}_{m_state}"]
                    ic_data = compute_ic_numpy(mask, np_stats)
                else:
                    mask_expr = daily_state_mask(factor, d_state) & \
                                min60_state_mask(factor, m_state)
                    ic_data = compute_ic_binary_fast(df, mask_expr, daily_stats)
                _process_combo(
                    ic_data, "critical_breakout_resonance",
                    factor, factor, d_state, m_state,
                    f"CRIT_{factor}_{d_state}__{m_state}",
                )

    print(f"\n  Part A 总 combo: {len(results)}")
    return pl.DataFrame(results) if results else pl.DataFrame()


# ============== Part B: Index 因子 combo ==============

def load_index_ohlcv(index_key: str, start_date: date, end_date: date) -> pl.DataFrame:
    """从通达信指数日线文件加载 OHLCV"""
    filepath = INDEX_DIR / INDEX_FILES[index_key]
    if not filepath.exists():
        print(f"  ⚠ 指数文件不存在: {filepath}")
        return pl.DataFrame()

    # GBK 解码, 逗号分隔
    lines = filepath.read_text(encoding="gbk", errors="ignore").splitlines()
    if len(lines) < 3:
        return pl.DataFrame()

    # 跳过前两行 (标题 + 表头), 从第三行开始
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

    df = pl.DataFrame(records).sort("date")
    return df


def compute_index_features(idx_df: pl.DataFrame) -> pl.DataFrame:
    """计算指数技术特征"""
    df = idx_df.sort("date")

    # 收益率
    df = df.with_columns([
        pl.col("close").pct_change(5).alias("ret_5d"),
        pl.col("close").pct_change(20).alias("ret_20d"),
    ])

    # 波动率 (20日收益率标准差)
    df = df.with_columns([
        pl.col("close").pct_change().rolling_std(20).alias("vol_20d"),
    ])

    # RSI(14)
    delta = pl.col("close").diff()
    gain = pl.when(delta > 0).then(delta).otherwise(0.0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0.0)
    avg_gain = gain.rolling_mean(14)
    avg_loss = loss.rolling_mean(14)
    rs = avg_gain / avg_loss
    df = df.with_columns([
        (100.0 - 100.0 / (1.0 + rs)).alias("rsi_14"),
    ])

    # MA 以上
    df = df.with_columns([
        pl.col("close").rolling_mean(5).alias("ma5"),
        pl.col("close").rolling_mean(20).alias("ma20"),
    ]).with_columns([
        (pl.col("close") > pl.col("ma5")).cast(pl.Float32).alias("above_ma5"),
        (pl.col("close") > pl.col("ma20")).cast(pl.Float32).alias("above_ma20"),
    ])

    return df


def add_index_quantiles(df: pl.DataFrame, feature: str, window: int = 120) -> pl.DataFrame:
    """为指数特征添加 rolling 分位列 (用于 6 状态分类)

    注意: 调用时列名为 {feature}, 重命名为 idx_{feature} 在调用后进行。
    分位列用 _idx_ 前缀, 与 index_state_mask 一致。
    """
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


def index_state_mask(feature: str, state: str) -> pl.Expr:
    """指数特征状态掩码 (与 daily_state_mask 逻辑相同, 列前缀 _idx_)"""
    val = pl.col(f"idx_{feature}")
    p10 = pl.col(f"_idx_p10_{feature}")
    p30 = pl.col(f"_idx_p30_{feature}")
    p70 = pl.col(f"_idx_p70_{feature}")
    p90 = pl.col(f"_idx_p90_{feature}")
    delta = pl.col(f"_idx_delta_{feature}")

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
    else:
        return pl.lit(False)


def run_part_b(df: pl.DataFrame, daily_stats: dict,
               start_date: date, end_date: date,
               use_numpy: bool = True) -> pl.DataFrame:
    """Part B: Index 因子 combo 探索 (per-date 极速优化版)

    核心优化: 指数状态掩码是 per-date 的 (同一日期所有个股共享),
    因此 stock_mask & idx_mask 的 per-date 统计可分解为乘积,
    将 per-combo 复杂度从 O(N=1.7M) 降到 O(n_dates=359), 加速 ~5000x。
    """
    print(f"\n{'='*70}")
    print(f" Part B: Index 因子 combo (指数特征 × 个股因子) [per-date 优化]")
    print(f"{'='*70}")

    factors = EXTENDED_FACTORS
    results = []

    for idx_key in INDEX_FILES:
        print(f"\n  [Index: {idx_key}]")
        idx_df = load_index_ohlcv(idx_key, start_date - timedelta(days=300), end_date)
        if idx_df.is_empty():
            print(f"    ⚠ 无数据, 跳过")
            continue
        print(f"    加载: {len(idx_df)} 行 ({idx_df['date'].min()} ~ {idx_df['date'].max()})")

        idx_df = compute_index_features(idx_df)
        for feat in INDEX_FEATURES:
            idx_df = add_index_quantiles(idx_df, feat)

        # 重命名特征列
        idx_df = idx_df.rename({f: f"idx_{f}" for f in INDEX_FEATURES})
        idx_df = idx_df.select(["date"] + [f"idx_{f}" for f in INDEX_FEATURES]
                               + [c for c in idx_df.columns if c.startswith("_idx_")])

        # join 到主 df (按 date+symbol 排序, 保持行顺序一致)
        df_b = df.join(idx_df, on="date", how="inner").sort(["date", "symbol"])
        print(f"    join 后: {len(df_b)} 行")

        if use_numpy:
            # 1. 预计算 numpy stats (per-date 的 n/mean_rr/var_rr)
            np_stats_b = precompute_numpy_stats(df_b)
            n_dates_b = np_stats_b["n_dates"]
            print(f"    numpy stats: {n_dates_b} dates")

            # 2. 预计算 stock 状态数组 (18 因子 × 12 状态 = 216)
            stock_arrays = precompute_state_arrays(df_b, factors)

            # 3. 预计算 stock per-date 统计 (关键优化!)
            #    对每个状态掩码, 预计算 per-date 的 na / sum_rr / mask_count
            stock_perdate_stats = precompute_stock_perdate_stats(stock_arrays, np_stats_b)

            # 4. 预计算 index 状态数组 (per-date, 6 特征 × 6 状态 = 36)
            print(f"    预计算 index 状态数组 (per-date, 对齐到 stock dates)...")
            t_idx = time.time()
            idx_dates = idx_df["date"].to_numpy()
            # 计算 idx_state per-date, 然后对齐到 np_stats_b 的 unique_dates
            dates_b = df_b["date"].to_numpy()
            unique_dates_b = dates_b[np.concatenate([[0], np.where(dates_b[:-1] != dates_b[1:])[0] + 1])]
            date_to_idx_row = {d: i for i, d in enumerate(idx_dates)}
            idx_row_per_date = np.array([
                date_to_idx_row.get(d, -1) for d in unique_dates_b
            ], dtype=np.int64)
            valid_date_mask = idx_row_per_date >= 0
            if not valid_date_mask.all():
                print(f"    ⚠ {(~valid_date_mask).sum()} 个日期无指数数据")

            idx_mask_per_date_arrays = {}  # {(feat, state): (n_dates_b,) bool}
            for feat in INDEX_FEATURES:
                for state in STATE_TYPES:
                    raw_mask = idx_df.select(
                        index_state_mask(feat, state).cast(pl.Boolean).alias("_m")
                    )["_m"].to_numpy()
                    aligned = np.zeros(n_dates_b, dtype=bool)
                    aligned[valid_date_mask] = raw_mask[idx_row_per_date[valid_date_mask]]
                    idx_mask_per_date_arrays[(feat, state)] = aligned
            print(f"    完成 ({time.time()-t_idx:.1f}s, {len(idx_mask_per_date_arrays)} 个 per-date 数组)")

        # combo 类型 D: 个股日线因子 × 指数日线特征
        # combo 类型 E: 个股 60min 因子 × 指数日线特征
        t0 = time.time()
        n_done = 0
        for feat in INDEX_FEATURES:
            for factor in factors:
                # D: 日线因子 × 指数特征
                for d_state in STATE_TYPES:
                    stock_key = f"_ds_{factor}_{d_state}"
                    for idx_state in STATE_TYPES:
                        if use_numpy:
                            ic_data = compute_ic_numpy_perdate(
                                stock_perdate_stats[stock_key],
                                idx_mask_per_date_arrays[(feat, idx_state)],
                                np_stats_b,
                            )
                        else:
                            mask_expr = daily_state_mask(factor, d_state) & index_state_mask(feat, idx_state)
                            ic_data = compute_ic_binary_fast(df_b, mask_expr, daily_stats)
                        if ic_data is None:
                            continue
                        ic_data["combo_type"] = "stock_daily_x_index"
                        ic_data["factor_a"] = factor
                        ic_data["factor_b"] = f"idx_{idx_key}_{feat}"
                        ic_data["period_a"] = "daily"
                        ic_data["period_b"] = f"index_{idx_key}"
                        ic_data["state_a"] = d_state
                        ic_data["state_b"] = idx_state
                        ic_data["event_signature"] = f"D_{factor}_{d_state}__I_{idx_key}_{feat}_{idx_state}"
                        results.append(ic_data)
                        n_done += 1

                # E: 60min 因子 × 指数特征
                for m_state in STATE_TYPES:
                    stock_key = f"_ms_{factor}_{m_state}"
                    for idx_state in STATE_TYPES:
                        if use_numpy:
                            ic_data = compute_ic_numpy_perdate(
                                stock_perdate_stats[stock_key],
                                idx_mask_per_date_arrays[(feat, idx_state)],
                                np_stats_b,
                            )
                        else:
                            mask_expr = min60_state_mask(factor, m_state) & index_state_mask(feat, idx_state)
                            ic_data = compute_ic_binary_fast(df_b, mask_expr, daily_stats)
                        if ic_data is None:
                            continue
                        ic_data["combo_type"] = "stock_min60_x_index"
                        ic_data["factor_a"] = factor
                        ic_data["factor_b"] = f"idx_{idx_key}_{feat}"
                        ic_data["period_a"] = "min60_eod"
                        ic_data["period_b"] = f"index_{idx_key}"
                        ic_data["state_a"] = m_state
                        ic_data["state_b"] = idx_state
                        ic_data["event_signature"] = f"M_{factor}_{m_state}__I_{idx_key}_{feat}_{idx_state}"
                        results.append(ic_data)
                        n_done += 1

            elapsed = time.time() - t0
            print(f"    {feat} 完成 ({n_done} 累计, {elapsed:.1f}s)")

        del df_b
        if use_numpy:
            del np_stats_b, stock_arrays, stock_perdate_stats, idx_mask_per_date_arrays
        gc.collect()

    print(f"\n  Part B 总 combo: {len(results)}")
    return pl.DataFrame(results) if results else pl.DataFrame()


# ============== Part C: Concept (行业板块) 因子 combo ==============

def load_concept_map() -> dict:
    """加载行业板块映射: symbol → concept_code

    文件格式 (GBK, 逗号分隔):
      板块代码,板块名称,股票代码,股票名称
      881002,煤炭开采,000552,长航凤凰
    """
    if not CONCEPT_MAP_FILE.exists():
        print(f"  ⚠ 板块映射文件不存在: {CONCEPT_MAP_FILE}")
        return {}

    symbol_to_concept = {}
    for line in CONCEPT_MAP_FILE.read_text(encoding="gbk", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        # 文件使用逗号分隔
        parts = line.split(",")
        if len(parts) < 4:
            continue
        concept_code, concept_name, symbol, name = parts[0], parts[1], parts[2], parts[3]
        # 验证 concept_code 和 symbol 为数字
        if not concept_code.isdigit() or not symbol.isdigit():
            continue
        if symbol not in symbol_to_concept:
            symbol_to_concept[symbol] = (concept_code, concept_name)
    return symbol_to_concept


def load_concept_klines(concept_code: str, start_date: date, end_date: date) -> pl.DataFrame:
    """加载行业板块 K 线"""
    # 行业板块文件命名: SH#881xxx.txt
    filepath = CONCEPT_KLINE_DIR / f"SH#{concept_code}.txt"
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
                "close": float(parts[4]),
            })
        except (ValueError, IndexError):
            continue

    if not records:
        return pl.DataFrame()

    return pl.DataFrame(records).sort("date")


def compute_concept_features(cdf: pl.DataFrame) -> pl.DataFrame:
    """计算板块技术特征 (与 compute_index_features 相同)"""
    df = cdf.sort("date")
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


def add_concept_quantiles(df: pl.DataFrame, feature: str, window: int = 120) -> pl.DataFrame:
    """为板块特征添加 rolling 分位列

    注意: 调用时列名为 {feature}, 重命名为 con_{feature} 在调用后进行。
    分位列用 _con_ 前缀, 与 concept_state_mask 一致。
    """
    c = pl.col(feature)
    rm = c.rolling_mean(window)
    rs = c.rolling_std(window)
    exprs = [
        (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_con_p10_{feature}"),
        (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_con_p30_{feature}"),
        (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_con_p70_{feature}"),
        (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_con_p90_{feature}"),
        c.diff().cast(pl.Float32).alias(f"_con_delta_{feature}"),
    ]
    return df.with_columns(exprs)


def concept_state_mask(feature: str, state: str) -> pl.Expr:
    """板块特征状态掩码"""
    val = pl.col(f"con_{feature}")
    p10 = pl.col(f"_con_p10_{feature}")
    p30 = pl.col(f"_con_p30_{feature}")
    p70 = pl.col(f"_con_p70_{feature}")
    p90 = pl.col(f"_con_p90_{feature}")
    delta = pl.col(f"_con_delta_{feature}")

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
    else:
        return pl.lit(False)


def run_part_c(df: pl.DataFrame, daily_stats: dict,
               start_date: date, end_date: date,
               use_numpy: bool = True) -> pl.DataFrame:
    """Part C: Concept (行业板块) 因子 combo 探索 (混合 numpy 优化)"""
    print(f"\n{'='*70}")
    print(f" Part C: Concept (行业板块) 因子 combo")
    print(f"{'='*70}")

    factors = EXTENDED_FACTORS

    # 1. 加载行业板块映射
    concept_map = load_concept_map()
    print(f"  行业板块映射: {len(concept_map)} 只股票")
    if not concept_map:
        return pl.DataFrame()

    # 2. 计算所有行业板块的特征, 合并为一个 per-date DataFrame
    unique_concepts = set(v[0] for v in concept_map.values())
    print(f"  唯一行业板块: {len(unique_concepts)} 个")

    concept_dfs = []
    t0 = time.time()
    for i, cc in enumerate(unique_concepts):
        cdf = load_concept_klines(cc, start_date - timedelta(days=300), end_date)
        if cdf.is_empty():
            continue
        cdf = compute_concept_features(cdf)
        for feat in CONCEPT_FEATURES:
            cdf = add_concept_quantiles(cdf, feat)
        cdf = cdf.rename({f: f"con_{f}" for f in CONCEPT_FEATURES})
        cdf = cdf.with_columns(pl.lit(cc).alias("concept_code"))
        keep_cols = ["date", "concept_code"] + [f"con_{f}" for f in CONCEPT_FEATURES] \
                    + [c for c in cdf.columns if c.startswith("_con_")]
        concept_dfs.append(cdf.select(keep_cols))

        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            print(f"    [{i+1}/{len(unique_concepts)}] 板块特征计算 ({elapsed:.1f}s)")

    if not concept_dfs:
        print("  ⚠ 无板块特征数据")
        return pl.DataFrame()

    all_concepts_df = pl.concat(concept_dfs, how="diagonal_relaxed")
    print(f"  全部板块特征: {len(all_concepts_df)} 行")

    # 3. 为 df 添加 concept_code 并 join 板块特征 (按 date+symbol 排序)
    map_df = pl.DataFrame([
        {"symbol": s, "concept_code": v[0]}
        for s, v in concept_map.items()
    ])
    df_c = df.join(map_df, on="symbol", how="inner")
    print(f"  股票-板块 join: {len(df_c)} 行 (原始 {len(df)})")

    df_c = df_c.join(all_concepts_df, on=["date", "concept_code"], how="inner").sort(["date", "symbol"])
    print(f"  板块特征 join: {len(df_c)} 行")

    # 4. 预计算 numpy stats + 状态数组
    if use_numpy:
        np_stats_c = precompute_numpy_stats(df_c)
        print(f"  numpy stats: {np_stats_c['n_dates']} dates")

        # 预计算 stock 状态数组 (18 因子 × 12 状态 = 216)
        stock_arrays = precompute_state_arrays(df_c, factors)

        # 预计算 concept 状态数组 (per-row, 6 特征 × 6 状态 = 36)
        print(f"  预计算 concept 状态数组...")
        t_con = time.time()
        concept_arrays = {}  # {(feat, state): per_row_bool_array}
        for feat in CONCEPT_FEATURES:
            for state in STATE_TYPES:
                mask_per_row = df_c.select(
                    concept_state_mask(feat, state).cast(pl.Boolean).alias("_m")
                )["_m"].to_numpy()
                concept_arrays[(feat, state)] = mask_per_row
        print(f"  完成 ({time.time()-t_con:.1f}s, {len(concept_arrays)} 个数组)")

    # 5. 计算 combo IC
    results = []
    t0 = time.time()
    n_done = 0
    for feat in CONCEPT_FEATURES:
        for factor in factors:
            # F: 个股日线因子 × 行业板块日线特征
            for d_state in STATE_TYPES:
                stock_key = f"_ds_{factor}_{d_state}"
                for c_state in STATE_TYPES:
                    if use_numpy:
                        mask = stock_arrays[stock_key] & concept_arrays[(feat, c_state)]
                        ic_data = compute_ic_numpy(mask, np_stats_c)
                    else:
                        mask_expr = daily_state_mask(factor, d_state) & concept_state_mask(feat, c_state)
                        ic_data = compute_ic_binary_fast(df_c, mask_expr, daily_stats)
                    if ic_data is None:
                        continue
                    ic_data["combo_type"] = "stock_daily_x_concept"
                    ic_data["factor_a"] = factor
                    ic_data["factor_b"] = f"con_{feat}"
                    ic_data["period_a"] = "daily"
                    ic_data["period_b"] = "concept_industry"
                    ic_data["state_a"] = d_state
                    ic_data["state_b"] = c_state
                    ic_data["event_signature"] = f"D_{factor}_{d_state}__C_{feat}_{c_state}"
                    results.append(ic_data)
                    n_done += 1

            # G: 个股 60min 因子 × 行业板块日线特征
            for m_state in STATE_TYPES:
                stock_key = f"_ms_{factor}_{m_state}"
                for c_state in STATE_TYPES:
                    if use_numpy:
                        mask = stock_arrays[stock_key] & concept_arrays[(feat, c_state)]
                        ic_data = compute_ic_numpy(mask, np_stats_c)
                    else:
                        mask_expr = min60_state_mask(factor, m_state) & concept_state_mask(feat, c_state)
                        ic_data = compute_ic_binary_fast(df_c, mask_expr, daily_stats)
                    if ic_data is None:
                        continue
                    ic_data["combo_type"] = "stock_min60_x_concept"
                    ic_data["factor_a"] = factor
                    ic_data["factor_b"] = f"con_{feat}"
                    ic_data["period_a"] = "min60_eod"
                    ic_data["period_b"] = "concept_industry"
                    ic_data["state_a"] = m_state
                    ic_data["state_b"] = c_state
                    ic_data["event_signature"] = f"M_{factor}_{m_state}__C_{feat}_{c_state}"
                    results.append(ic_data)
                    n_done += 1

        elapsed = time.time() - t0
        print(f"    {feat} 完成 ({n_done} 累计, {elapsed:.1f}s)")

    del df_c, all_concepts_df
    if use_numpy:
        del np_stats_c, stock_arrays, concept_arrays
    gc.collect()

    print(f"\n  Part C 总 combo: {len(results)}")
    return pl.DataFrame(results) if results else pl.DataFrame()


# ============== 主流程 ==============

def main():
    parser = argparse.ArgumentParser(description="Phase 10: 扩展 combo 探索空间")
    parser.add_argument("--part", default="all", choices=["a", "b", "c", "all"],
                        help="运行部分: a/b/c/all (默认 all)")
    args = parser.parse_args()

    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 10: 扩展 combo 探索空间")
    print(f"{'='*70}")
    print(f" 扩展因子 ({len(EXTENDED_FACTORS)}): {EXTENDED_FACTORS}")
    print(f" 运行部分: {args.part}")

    # 1. 加载数据
    start_date = date(2025, 1, 2)
    end_date = date(2026, 6, 30)
    print(f"\n[1/5] 加载数据 ({start_date} ~ {end_date})")

    print(f"  加载日线 CS ({len(EXTENDED_FACTORS)} 因子)...")
    daily_cs = load_daily_cs(start_date, end_date, EXTENDED_FACTORS)
    print(f"  日线 CS: {len(daily_cs)} 行")

    print(f"  加载 60min EOD CS...")
    min60_eod = load_min60_eod(start_date, end_date, EXTENDED_FACTORS)
    print(f"  60min EOD: {len(min60_eod)} 行")

    print(f"  加载收盘价 + 前向收益...")
    closes = load_close_prices(start_date, end_date)

    # join (按 date 排序, 便于 numpy 向量化; over("symbol") 不受影响)
    df = closes.select(["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
                       + [f"_rr_{n}d" for n in IC_PERIODS])
    df = df.join(daily_cs, on=["date", "symbol"], how="inner")
    df = df.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.sort(["date", "symbol"])
    print(f"  join 后: {len(df)} 行")

    # 2. 添加 rolling 分位列
    print(f"\n[2/5] 添加 rolling 分位列")
    for factor in EXTENDED_FACTORS:
        df = add_daily_quantiles(df, factor)
        df = add_min60_quantiles(df, factor)
    print(f"  完成 (日线 {ROLL_WINDOW_D}日, 60min {ROLL_WINDOW_M}日)")

    # 3. 预计算每日统计量 (用于优化 IC)
    print(f"\n[3/5] 预计算每日统计量")
    rr_cols = [f"_rr_{n}d" for n in IC_PERIODS]
    if not all(c in df.columns for c in rr_cols):
        df = precompute_daily_rr(df)
        print(f"  重新计算 _rr 列")
    else:
        print(f"  _rr 列已存在 (来自 closes)")

    daily_stats = compute_daily_stats(df)
    print(f"  polars daily_stats 完成 (IC periods: {IC_PERIODS})")

    # 3b. numpy 预计算 (状态数组 + numpy stats)
    np_stats = precompute_numpy_stats(df)
    print(f"  numpy stats 完成 ({np_stats['n_dates']} dates, {np_stats['n_months']} months)")

    state_arrays = None
    if args.part in ("a", "all"):
        print(f"\n  预计算 Part A 状态数组...")
        state_arrays = precompute_state_arrays(df, EXTENDED_FACTORS)

    # 4. 运行选定的部分
    all_results = []

    if args.part in ("a", "all"):
        print(f"\n[4/5] Part A: 扩展 CS 因子 combo")
        part_a = run_part_a(df, daily_stats, state_arrays=state_arrays, np_stats=np_stats)
        if len(part_a) > 0:
            all_results.append(part_a)
        # 释放状态数组内存
        del state_arrays
        gc.collect()

    if args.part in ("b", "all"):
        print(f"\n[4b/5] Part B: Index 因子 combo")
        part_b = run_part_b(df, daily_stats, start_date, end_date, use_numpy=True)
        if len(part_b) > 0:
            all_results.append(part_b)

    if args.part in ("c", "all"):
        print(f"\n[4c/5] Part C: Concept 因子 combo")
        part_c = run_part_c(df, daily_stats, start_date, end_date, use_numpy=True)
        if len(part_c) > 0:
            all_results.append(part_c)

    if not all_results:
        print("\n✗ 无有效 combo")
        return

    # 5. 合并 + 筛选 + 保存
    print(f"\n[5/5] 合并 + 筛选 + 保存")
    ic_df = pl.concat(all_results, how="diagonal_relaxed")
    print(f"  全量 combo: {len(ic_df)}")

    screened = ic_df.filter(
        (pl.col("fused_ic").abs() > IC_THRESHOLD)
        & (pl.col("stability") > STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
    ).sort("fused_ic", descending=True)
    print(f"  筛选后 (|IC|>{IC_THRESHOLD}, stab>{STABILITY_THRESHOLD}, support>={SUPPORT_MIN}): {len(screened)}")

    # 保存
    ic_path = OUTPUT_DIR / "extended_combo_ic.parquet"
    ic_df.write_parquet(str(ic_path))
    print(f"\n  全量 IC: {ic_path} ({len(ic_df)} 行)")

    screened_path = OUTPUT_DIR / "extended_combo_screened.parquet"
    screened.write_parquet(str(screened_path))
    print(f"  筛选后: {screened_path} ({len(screened)} 行)")

    # 统计
    print(f"\n{'='*100}")
    print(f" 按 combo 类型统计")
    print(f"{'='*100}")
    type_stats = screened.group_by("combo_type").agg([
        pl.len().alias("n"),
        pl.col("fused_ic").mean().alias("avg_ic"),
        pl.col("stability").mean().alias("avg_stab"),
        pl.col("support").mean().alias("avg_support"),
    ]).sort("n", descending=True)
    print(type_stats)

    # Top 30 combo
    print(f"\n{'='*100}")
    print(f" Top 30 扩展 combo (按 |fused_ic| 排序)")
    print(f"{'='*100}")
    print(f"  {'event_signature':<60} {'fused_ic':>9} {'stab':>6} {'support':>8} {'type':<30}")
    print(f"  {'-'*60} {'-'*9} {'-'*6} {'-'*8} {'-'*30}")
    for r in screened.head(30).iter_rows(named=True):
        sig = r["event_signature"]
        if len(sig) > 60:
            sig = sig[:57] + "..."
        print(f"  {sig:<60} {r['fused_ic']:>9.4f} {r['stability']:>6.2f} {r['support']:>8} {r['combo_type']:<30}")

    # 新因子 vs 原试点因子对比
    print(f"\n{'='*100}")
    print(f" 新因子 vs 原试点因子 (筛选后 combo 数对比)")
    print(f"{'='*100}")
    pilot_set = {"rsi1", "macd", "k", "vol", "cci"}
    new_set = set(EXTENDED_FACTORS) - pilot_set
    pilot_combos = screened.filter(
        pl.col("factor_a").is_in(list(pilot_set)) & pl.col("factor_b").is_in(list(pilot_set))
    )
    new_combos = screened.filter(
        pl.col("factor_a").is_in(list(new_set)) | pl.col("factor_b").is_in(list(new_set))
    )
    print(f"  原试点因子 combo: {len(pilot_combos)}")
    print(f"  含新因子 combo:   {len(new_combos)}")

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f" 总耗时: {elapsed:.1f}s ({elapsed/60:.1f}分钟)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
