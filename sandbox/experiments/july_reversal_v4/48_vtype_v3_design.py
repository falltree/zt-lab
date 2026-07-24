"""48号: vtype V3 设计 — 基于47号发现应用真假反弹差异

核心目标:
  在 vtype V2 基础上, 应用 47号发现的真假反弹差异信号,
  设计 V3 的过滤条件和评分机制, 通过 replay 验证 V3 vs V2.

47号核心发现:
  1. 回撤深度是最强区分信号:
     - pre_ret_20d: IC=-0.32 (真反弹 -17% vs 假反弹 +3%)
     - 真反弹 = 长期下跌后反弹; 假反弹 = 前期涨势中短期回调后反弹
  2. 波动率扩张:
     - d_delta3_band_width: IC=+0.32 (真反弹 +8.6 vs 假反弹 +0.35)
  3. 因子状态分布差异 (真反弹偏向 extreme, 假反弹偏向 break_up_p30):
     正信号 (→真反弹): d_dif_extreme_low, d_dea_extreme_low, d_rsi3_extreme_low,
                       d_adtm_extreme_low, d_mdi_extreme_high, m_macd_extreme_high,
                       m_qd_extreme_high, m_rsi1_extreme_high
     负信号 (→假反弹): m_qd_break_up_p30, d_rsi3_trend_up, m_rsi1_break_up_p30,
                       m_cci_break_up_p30, d_sd_trend_dn, d_adx_trend_dn

V3 方案 (5种, 比较验证):
  V3-A: V2 + pre_ret_20d <= -10% (回撤深度二次过滤)
  V3-B: V2 + d_delta3_band_width > 0 (波动率扩张二次过滤)
  V3-C: V2 + 正信号加分 (8个真反弹偏向状态)
  V3-D: V2 - 负信号减分 (6个假反弹偏向状态)
  V3-E: V2 + 正信号 - 负信号 + 回撤深度加权 (综合)

对比基准:
  V2: mean=1.69%, win_rate=50.97%, big_up=19.50%, big_dn=22.04% (46号验证)

输出:
  - 各方案的 IC, mean, win_rate, big_up, big_dn
  - 6-7月假反弹过滤效果
  - 最优 V3 方案选定
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from collections import defaultdict
from datetime import date, timedelta, time as dtime
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# ============== 因子集 (精简, 仅 V2 + V3 所需) ==============

# V2 事件所需因子
V2_DAILY = ["rsi1", "rsi2", "rsi3", "mdi", "qd"]
V2_MIN60 = ["rsi1", "vol", "cci", "macd"]

# V3 正/负信号额外所需因子 (日线)
V3_EXTRA_DAILY = ["dif", "dea", "adtm", "band_width", "sd", "adx"]
# V3 正/负信号额外所需因子 (60min): qd 已在 V2 列表外, 需补充
V3_EXTRA_MIN60 = ["qd"]

DAILY_FACTORS = sorted(set(V2_DAILY + V3_EXTRA_DAILY))  # 11 个
MIN60_FACTORS = sorted(set(V2_MIN60 + V3_EXTRA_MIN60))  # 5 个

# ============== V2 事件 (与 vtype_species.py 一致) ==============

V2_EVENTS = [
    ("rsi3", "extreme_low", "rsi1", "extreme_high", 0.0909),
    ("rsi2", "extreme_low", "rsi1", "extreme_high", 0.0944),
    ("rsi3", "extreme_low", "vol", "extreme_high", 0.0776),
    ("mdi", "extreme_high", "rsi1", "extreme_high", 0.0762),
    ("qd", "break_up_p30", "rsi1", "extreme_high", 0.0759),
    ("rsi3", "extreme_low", "cci", "extreme_high", 0.0716),
    ("rsi3", "extreme_low", "macd", "extreme_high", 0.0680),
    ("rsi1", "extreme_low", "vol", "extreme_high", 0.0850),
    ("rsi1", "extreme_low", "macd", "extreme_low", 0.0699),
    ("rsi2", "extreme_low", "cci", "extreme_high", 0.0731),
]

# ============== V3 正/负信号状态 (基于47号发现) ==============
# (factor, state, weight) — weight = |diff|/100 (47号占比差异)

# 正信号 (→真反弹, 加分)
V3_POS_SIGNALS = [
    # 日线 (47号第四节, diff_std Top)
    ("dif", "extreme_low", 0.1868),         # +18.68%
    ("dea", "extreme_low", 0.1831),         # +18.31%
    ("rsi3", "extreme_low", 0.1808),        # +18.08%
    ("adtm", "extreme_low", 0.1720),        # +17.20%
    ("mdi", "extreme_high", 0.1661),        # +16.61%
    # 60min EOD
    ("macd", "extreme_high", 0.1697),       # +16.97% (m_macd)
    ("qd", "extreme_high", 0.1678),         # +16.78% (m_qd)
    ("rsi1", "extreme_high", 0.1658),       # +16.58% (m_rsi1)
]

# 负信号 (→假反弹, 减分)
V3_NEG_SIGNALS = [
    # 60min EOD
    ("qd", "break_up_p30", 0.1759),         # -17.59% (m_qd)
    ("rsi1", "break_up_p30", 0.1566),       # -15.66% (m_rsi1)
    ("cci", "break_up_p30", 0.1462),        # -14.62% (m_cci)
    # 日线
    ("rsi3", "trend_up", 0.1569),           # -15.69%
    ("sd", "trend_dn", 0.1431),             # -14.31%
    ("adx", "trend_dn", 0.1315),            # -13.15%
]

# 正/负信号前缀映射 (m_=60min, d_=日线)
# 通过显式分组避免歧义
V3_POS_DAILY = [(f, s, w) for f, s, w in V3_POS_SIGNALS if f in ["dif", "dea", "adtm", "mdi"]]
V3_POS_DAILY.append(("rsi3", "extreme_low", 0.1808))  # rsi3 在日线
V3_POS_MIN60 = [(f, s, w) for f, s, w in V3_POS_SIGNALS if f in ["macd", "qd", "rsi1"]]

V3_NEG_DAILY = [(f, s, w) for f, s, w in V3_NEG_SIGNALS if f in ["rsi3", "sd", "adx"]]
V3_NEG_MIN60 = [(f, s, w) for f, s, w in V3_NEG_SIGNALS if f in ["qd", "rsi1", "cci"]]

# ============== 状态 Z 值 / Rolling 窗口 ==============

Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

ROLL_WINDOW_D = 120
ROLL_WINDOW_M = 20

WARMUP_DAYS = 400
TOP_N = 20

OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "48_vtype_v3_design.txt"


def list_parquet_files(start, end, base_dir):
    files = []
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_chunk(start_date, end_date, warmup_days=WARMUP_DAYS):
    """加载一个chunk: 日线CS + 60min EOD + raw close (含 warmup)"""
    warmup_start = start_date - timedelta(days=warmup_days)

    cs_files = list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    daily_cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + DAILY_FACTORS)
    daily_cs = daily_cs.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )
    daily_cs = daily_cs.rename({f: f"d_{f}" for f in DAILY_FACTORS})

    m60_files = list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    m60_dfs = []
    for f in m60_files:
        try:
            m60 = pl.read_parquet(f, columns=["symbol", "datetime"] + MIN60_FACTORS)
            m60 = m60.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if m60.is_empty():
                continue
            m60 = m60.with_columns(pl.col("datetime").dt.date().alias("date"))
            m60 = m60.drop("datetime")
            m60 = m60.rename({f: f"m_{f}" for f in MIN60_FACTORS})
            m60_dfs.append(m60)
        except Exception:
            continue
    if not m60_dfs:
        return pl.DataFrame()
    min60_eod = pl.concat(m60_dfs, how="diagonal_relaxed")
    min60_eod = min60_eod.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )

    raw_files = list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "close"])
    raw = raw.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= end_date)
    )

    df = daily_cs.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.join(raw, on=["date", "symbol"], how="left")
    df = df.sort(["symbol", "date"])

    del daily_cs, min60_eod, raw
    gc.collect()
    return df


def add_features(df: pl.DataFrame) -> pl.DataFrame:
    """添加所有 V2/V3 所需特征列"""

    # 1. 回撤特征
    for n in [5, 10, 20]:
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(n).over("symbol")) - 1.0)
            .cast(pl.Float32).alias(f"pre_ret_{n}d")
        )

    # 2. 当日反弹
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )

    # 3. d_delta3_band_width (T-3→T 变化)
    c = pl.col("d_band_width")
    df = df.with_columns(c.shift(3).over("symbol").cast(pl.Float32).alias("_d_prev3_band_width"))
    df = df.with_columns(
        (c - pl.col("_d_prev3_band_width")).cast(pl.Float32).alias("d_delta3_band_width")
    )
    df = df.drop("_d_prev3_band_width")

    # 4. 日线 + 60min rolling 分位 (用于 6 状态判定)
    for f in DAILY_FACTORS:
        c = pl.col(f"d_{f}")
        rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_d_p10_{f}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_d_p30_{f}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_d_p70_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_d_p90_{f}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_d_delta_{f}"),
            c.shift(1).over("symbol").cast(pl.Float32).alias(f"_d_prev1_{f}"),
        ])

    for f in MIN60_FACTORS:
        c = pl.col(f"m_{f}")
        rm = c.rolling_mean(ROLL_WINDOW_M).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW_M).over("symbol")
        df = df.with_columns([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_m_p10_{f}"),
            (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_m_p30_{f}"),
            (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_m_p70_{f}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_m_p90_{f}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_m_delta_{f}"),
            c.shift(1).over("symbol").cast(pl.Float32).alias(f"_m_prev1_{f}"),
        ])

    return df


def _state_mask(prefix: str, factor: str, state: str):
    """通用因子状态 mask (prefix='d_' or 'm_')"""
    val = pl.col(f"{prefix}{factor}")
    p10 = pl.col(f"_{prefix[0]}_p10_{factor}")
    p30 = pl.col(f"_{prefix[0]}_p30_{factor}")
    p70 = pl.col(f"_{prefix[0]}_p70_{factor}")
    p90 = pl.col(f"_{prefix[0]}_p90_{factor}")
    delta = pl.col(f"_{prefix[0]}_delta_{factor}")
    prev = pl.col(f"_{prefix[0]}_prev1_{factor}")
    not_null = val.is_not_null()

    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev >= p70) & (val < p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & not_null & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & not_null & delta.is_not_null()
    raise ValueError(f"Unknown state: {state}")


def compute_all_scores(df: pl.DataFrame) -> pl.DataFrame:
    """在已加 rolling 分位的 df 上计算 V2 + 5种 V3 评分

    基础过滤: pre_ret_5d <= -5% AND daily_ret > 0.03
    评分公式:
      V2_score = sum(IC_v2 * event_hit)  (10 个事件)
      V3_pos_bonus = sum(w_pos * pos_signal_hit)  (8 个正信号)
      V3_neg_penalty = sum(w_neg * neg_signal_hit)  (6 个负信号)
      V3_depth_weight = 1 + |pre_ret_20d| / 0.3  (回撤深度加权, 越深权重越大)

    5种 V3 方案:
      V3-A: V2_score (仅 pre_ret_20d <= -10% 的样本)
      V3-B: V2_score (仅 d_delta3_band_width > 0 的样本)
      V3-C: V2_score + V3_pos_bonus
      V3-D: V2_score - V3_neg_penalty
      V3-E: (V2_score + V3_pos_bonus - V3_neg_penalty) * V3_depth_weight

    Returns:
        DataFrame [date, symbol, close, fwd_ret_5d,
                   v2_score, v3a_score, v3b_score, v3c_score, v3d_score, v3e_score,
                   v3a_valid, v3b_valid, v3c_valid, v3d_valid, v3e_valid]
    """
    # ===== V2 事件 mask =====
    v2_evt_cols = []
    for i, (fa, sa, fb, sb, ic) in enumerate(V2_EVENTS):
        col = f"_v2_evt_{i}"
        d_mask = _state_mask("d_", fa, sa)
        m_mask = _state_mask("m_", fb, sb)
        df = df.with_columns((d_mask & m_mask).cast(pl.Float32).alias(col))
        v2_evt_cols.append((col, ic))

    v2_score_expr = pl.sum_horizontal([pl.col(c) * ic for c, ic in v2_evt_cols])
    df = df.with_columns(v2_score_expr.cast(pl.Float32).alias("v2_score"))

    # ===== V3 正信号 mask (加分) =====
    pos_cols = []
    for f, s, w in V3_POS_DAILY:
        col = f"_pos_d_{f}_{s}"
        df = df.with_columns(_state_mask("d_", f, s).cast(pl.Float32).alias(col))
        pos_cols.append((col, w))
    for f, s, w in V3_POS_MIN60:
        col = f"_pos_m_{f}_{s}"
        df = df.with_columns(_state_mask("m_", f, s).cast(pl.Float32).alias(col))
        pos_cols.append((col, w))

    pos_bonus_expr = pl.sum_horizontal([pl.col(c) * w for c, w in pos_cols])
    df = df.with_columns(pos_bonus_expr.cast(pl.Float32).alias("v3_pos_bonus"))

    # ===== V3 负信号 mask (减分) =====
    neg_cols = []
    for f, s, w in V3_NEG_DAILY:
        col = f"_neg_d_{f}_{s}"
        df = df.with_columns(_state_mask("d_", f, s).cast(pl.Float32).alias(col))
        neg_cols.append((col, w))
    for f, s, w in V3_NEG_MIN60:
        col = f"_neg_m_{f}_{s}"
        df = df.with_columns(_state_mask("m_", f, s).cast(pl.Float32).alias(col))
        neg_cols.append((col, w))

    neg_penalty_expr = pl.sum_horizontal([pl.col(c) * w for c, w in neg_cols])
    df = df.with_columns(neg_penalty_expr.cast(pl.Float32).alias("v3_neg_penalty"))

    # ===== 回撤深度加权 =====
    df = df.with_columns(
        (1.0 + (pl.col("pre_ret_20d").abs() / 0.3)).cast(pl.Float32).alias("v3_depth_weight")
    )

    # ===== 基础过滤 (V2 同款) =====
    base_mask = (pl.col("pre_ret_5d") <= -0.05) & (pl.col("daily_ret") > 0.03)

    # ===== 各方案 valid mask + score =====
    # V2: 基础过滤 + v2_score > 0
    df = df.with_columns((base_mask & (pl.col("v2_score") > 0)).alias("v2_valid"))

    # V3-A: V2 + pre_ret_20d <= -10%
    df = df.with_columns(
        (base_mask & (pl.col("pre_ret_20d") <= -0.10) & (pl.col("v2_score") > 0)).alias("v3a_valid")
    )
    df = df.with_columns(pl.col("v2_score").alias("v3a_score"))

    # V3-B: V2 + d_delta3_band_width > 0
    df = df.with_columns(
        (base_mask & (pl.col("d_delta3_band_width") > 0) & (pl.col("v2_score") > 0)).alias("v3b_valid")
    )
    df = df.with_columns(pl.col("v2_score").alias("v3b_score"))

    # V3-C: V2 + 正信号加分
    df = df.with_columns(
        (base_mask & ((pl.col("v2_score") + pl.col("v3_pos_bonus")) > 0)).alias("v3c_valid")
    )
    df = df.with_columns(
        (pl.col("v2_score") + pl.col("v3_pos_bonus")).cast(pl.Float32).alias("v3c_score")
    )

    # V3-D: V2 - 负信号减分
    df = df.with_columns(
        (base_mask & ((pl.col("v2_score") - pl.col("v3_neg_penalty")) > 0)).alias("v3d_valid")
    )
    df = df.with_columns(
        (pl.col("v2_score") - pl.col("v3_neg_penalty")).cast(pl.Float32).alias("v3d_score")
    )

    # V3-E: 综合 (V2 + pos - neg) * depth_weight
    v3e_raw = (pl.col("v2_score") + pl.col("v3_pos_bonus") - pl.col("v3_neg_penalty"))
    df = df.with_columns(
        (base_mask & (v3e_raw > 0)).alias("v3e_valid")
    )
    df = df.with_columns(
        (v3e_raw * pl.col("v3_depth_weight")).cast(pl.Float32).alias("v3e_score")
    )

    # 计算 T+5d 收益 (用于评估)
    df = df.with_columns(
        ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )

    # 只保留需要的列
    keep_cols = ["date", "symbol", "fwd_ret_5d",
                 "v2_score", "v3a_score", "v3b_score", "v3c_score", "v3d_score", "v3e_score",
                 "v2_valid", "v3a_valid", "v3b_valid", "v3c_valid", "v3d_valid", "v3e_valid"]
    df = df.select(keep_cols)
    return df


def replay_topn(df: pl.DataFrame, score_col: str, valid_col: str,
                top_n: int = TOP_N) -> pl.DataFrame:
    """对单个月的数据, 按每日 score_col 取 top_n (仅 valid_col=True 的样本)

    Returns:
        DataFrame [date, symbol, fwd_ret_5d, score]
    """
    valid = df.filter(pl.col(valid_col) & pl.col("fwd_ret_5d").is_not_null())
    if valid.is_empty():
        return pl.DataFrame()
    valid = valid.sort(["date", score_col], descending=[False, True])
    valid = valid.group_by("date", maintain_order=True).head(top_n)
    return valid.select(["date", "symbol", "fwd_ret_5d", pl.col(score_col).alias("score")])


def calc_metrics(topn_df: pl.DataFrame) -> dict:
    """计算 top20 的评估指标"""
    if topn_df.is_empty():
        return {"n": 0, "mean": 0, "win_rate": 0, "big_up": 0, "big_dn": 0, "ic": 0}

    rets = topn_df["fwd_ret_5d"].to_numpy()
    n = len(rets)
    mean = float(np.mean(rets))
    win_rate = float(np.mean(rets > 0))
    big_up = float(np.mean(rets >= 0.08))
    big_dn = float(np.mean(rets <= -0.05))

    # IC = score vs fwd_ret_5d
    scores = topn_df["score"].to_numpy()
    if len(scores) > 10 and np.std(scores) > 1e-8 and np.std(rets) > 1e-8:
        ic = float(np.corrcoef(scores, rets)[0, 1])
    else:
        ic = 0.0

    return {"n": n, "mean": mean, "win_rate": win_rate, "big_up": big_up, "big_dn": big_dn, "ic": ic}


def calc_monthly_metrics(topn_df: pl.DataFrame) -> pl.DataFrame:
    """按月统计指标"""
    if topn_df.is_empty():
        return pl.DataFrame()
    return (
        topn_df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ])
        .group_by(["year", "month"])
        .agg([
            pl.len().alias("n"),
            pl.col("fwd_ret_5d").mean().alias("mean"),
            (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate"),
            (pl.col("fwd_ret_5d") >= 0.08).mean().alias("big_up"),
            (pl.col("fwd_ret_5d") <= -0.05).mean().alias("big_dn"),
        ])
        .sort(["year", "month"])
    )


def main():
    print("=" * 100)
    print("48号: vtype V3 设计 — 基于47号发现应用真假反弹差异")
    print("=" * 100)

    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 17)

    print(f"\n分析范围: {start_date} ~ {end_date}")
    print(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    print(f"\nV2 基准 (46号): mean=1.69%, win_rate=50.97%, big_up=19.50%, big_dn=22.04%")
    print(f"\nV3 方案:")
    print(f"  V3-A: V2 + pre_ret_20d <= -10% (回撤深度过滤)")
    print(f"  V3-B: V2 + d_delta3_band_width > 0 (波动率扩张过滤)")
    print(f"  V3-C: V2 + 8个正信号加分")
    print(f"  V3-D: V2 - 6个负信号减分")
    print(f"  V3-E: (V2 + pos - neg) * depth_weight (综合)")

    # 按月分块
    month_to_dates = defaultdict(list)
    cs_files = list_parquet_files(start_date, end_date, CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            df_d = pl.read_parquet(f, columns=["date"])
            for d in df_d["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted([d for d in all_dates if start_date <= d <= end_date])
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    # 各方案的 top20 结果
    v2_topn_list, v3a_list, v3b_list, v3c_list, v3d_list, v3e_list = [], [], [], [], [], []

    chunk_num = 0
    total_chunks = len(month_to_dates)

    for (yr, mo), dates in sorted(month_to_dates.items()):
        chunk_num += 1
        chunk_start = dates[0]
        chunk_end = dates[-1]
        if chunk_num % 6 == 0 or chunk_num == total_chunks:
            print(f"  [{chunk_num}/{total_chunks}] {yr}-{mo:02d}...")

        try:
            df = load_chunk(chunk_start, chunk_end)
            if df.is_empty():
                continue

            df = add_features(df)
            scored = compute_all_scores(df)

            # V2
            v2_top = replay_topn(scored, "v2_score", "v2_valid")
            if not v2_top.is_empty():
                v2_topn_list.append(v2_top)

            # V3-A
            v3a_top = replay_topn(scored, "v3a_score", "v3a_valid")
            if not v3a_top.is_empty():
                v3a_list.append(v3a_top)

            # V3-B
            v3b_top = replay_topn(scored, "v3b_score", "v3b_valid")
            if not v3b_top.is_empty():
                v3b_list.append(v3b_top)

            # V3-C
            v3c_top = replay_topn(scored, "v3c_score", "v3c_valid")
            if not v3c_top.is_empty():
                v3c_list.append(v3c_top)

            # V3-D
            v3d_top = replay_topn(scored, "v3d_score", "v3d_valid")
            if not v3d_top.is_empty():
                v3d_list.append(v3d_top)

            # V3-E
            v3e_top = replay_topn(scored, "v3e_score", "v3e_valid")
            if not v3e_top.is_empty():
                v3e_list.append(v3e_top)

            del df, scored
            gc.collect()
        except Exception as e:
            print(f"    ERROR {yr}-{mo}: {e}")
            continue

    # 合并所有方案
    print(f"\n合并所有chunk...")
    v2_all = pl.concat(v2_topn_list, how="diagonal_relaxed") if v2_topn_list else pl.DataFrame()
    v3a_all = pl.concat(v3a_list, how="diagonal_relaxed") if v3a_list else pl.DataFrame()
    v3b_all = pl.concat(v3b_list, how="diagonal_relaxed") if v3b_list else pl.DataFrame()
    v3c_all = pl.concat(v3c_list, how="diagonal_relaxed") if v3c_list else pl.DataFrame()
    v3d_all = pl.concat(v3d_list, how="diagonal_relaxed") if v3d_list else pl.DataFrame()
    v3e_all = pl.concat(v3e_list, how="diagonal_relaxed") if v3e_list else pl.DataFrame()

    # ===== 整体指标对比 =====
    print(f"\n{'='*100}")
    print("整体指标对比 (2022-01-01 ~ 2026-07-17)")
    print(f"{'='*100}")

    schemes = [
        ("V2 (基准)", v2_all),
        ("V3-A (回撤深度过滤)", v3a_all),
        ("V3-B (波动率扩张过滤)", v3b_all),
        ("V3-C (正信号加分)", v3c_all),
        ("V3-D (负信号减分)", v3d_all),
        ("V3-E (综合)", v3e_all),
    ]

    lines = []
    lines.append("=" * 100)
    lines.append("48号: vtype V3 设计 — 基于47号发现应用真假反弹差异")
    lines.append("=" * 100)
    lines.append(f"分析范围: {start_date} ~ {end_date}")
    lines.append(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    lines.append("")
    lines.append("V3 方案:")
    lines.append("  V3-A: V2 + pre_ret_20d <= -10% (回撤深度二次过滤)")
    lines.append("  V3-B: V2 + d_delta3_band_width > 0 (波动率扩张二次过滤)")
    lines.append("  V3-C: V2 + 8个正信号加分 (真反弹偏向状态)")
    lines.append("  V3-D: V2 - 6个负信号减分 (假反弹偏向状态)")
    lines.append("  V3-E: (V2 + pos - neg) * depth_weight (综合)")
    lines.append("")
    lines.append("=" * 100)
    lines.append("一、整体指标对比 (2022-01-01 ~ 2026-07-17)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'方案':<25} {'n':>8} {'mean':>10} {'win_rate':>10} {'big_up':>10} {'big_dn':>10} {'IC':>10}")
    lines.append("  " + "-" * 90)

    overall_results = []
    for name, dfx in schemes:
        m = calc_metrics(dfx)
        overall_results.append((name, m))
        lines.append(
            f"  {name:<25} {m['n']:>8} {m['mean']*100:>9.2f}% {m['win_rate']*100:>9.2f}% "
            f"{m['big_up']*100:>9.2f}% {m['big_dn']*100:>9.2f}% {m['ic']:>9.4f}"
        )

    # ===== 6-7月指标对比 (假反弹重灾区) =====
    lines.append("")
    lines.append("=" * 100)
    lines.append("二、6-7月指标对比 (假反弹重灾区, 2022~2026 所有6-7月)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'方案':<25} {'n':>8} {'mean':>10} {'win_rate':>10} {'big_up':>10} {'big_dn':>10}")
    lines.append("  " + "-" * 80)

    for name, dfx in schemes:
        if dfx.is_empty():
            lines.append(f"  {name:<25} {'无数据':>8}")
            continue
        df_junjul = dfx.filter(pl.col("date").dt.month().is_in([6, 7]))
        m = calc_metrics(df_junjul)
        lines.append(
            f"  {name:<25} {m['n']:>8} {m['mean']*100:>9.2f}% {m['win_rate']*100:>9.2f}% "
            f"{m['big_up']*100:>9.2f}% {m['big_dn']*100:>9.2f}%"
        )

    # ===== 2026年6-7月指标对比 (本次假反弹集中期) =====
    lines.append("")
    lines.append("=" * 100)
    lines.append("三、2026年6-7月指标对比 (本次假反弹集中期)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'方案':<25} {'n':>8} {'mean':>10} {'win_rate':>10} {'big_up':>10} {'big_dn':>10}")
    lines.append("  " + "-" * 80)

    for name, dfx in schemes:
        if dfx.is_empty():
            lines.append(f"  {name:<25} {'无数据':>8}")
            continue
        df_2026_junjul = dfx.filter(
            (pl.col("date").dt.year() == 2026) &
            (pl.col("date").dt.month().is_in([6, 7]))
        )
        m = calc_metrics(df_2026_junjul)
        lines.append(
            f"  {name:<25} {m['n']:>8} {m['mean']*100:>9.2f}% {m['win_rate']*100:>9.2f}% "
            f"{m['big_up']*100:>9.2f}% {m['big_dn']*100:>9.2f}%"
        )

    # ===== 按月对比 (V2 vs 最优V3) =====
    # 先找出最优V3 (mean最高)
    v3_results = [
        ("V3-A", v3a_all),
        ("V3-B", v3b_all),
        ("V3-C", v3c_all),
        ("V3-D", v3d_all),
        ("V3-E", v3e_all),
    ]
    best_v3_name, best_v3_df = max(v3_results, key=lambda x: calc_metrics(x[1])["mean"])

    lines.append("")
    lines.append("=" * 100)
    lines.append(f"四、按月对比 V2 vs {best_v3_name} (最优V3)")
    lines.append("=" * 100)
    lines.append("")

    v2_monthly = calc_monthly_metrics(v2_all)
    best_monthly = calc_monthly_metrics(best_v3_df)

    if not v2_monthly.is_empty() and not best_monthly.is_empty():
        merged = v2_monthly.join(best_monthly, on=["year", "month"], how="outer", suffix="_best")
        merged = merged.sort(["year", "month"])

        lines.append(f"  {'年-月':<10} {'V2 n':>6} {'V2 mean':>10} {'V2 big_dn':>10}  "
                     f"{best_v3_name+' n':>8} {best_v3_name+' mean':>12} {best_v3_name+' big_dn':>12}")
        lines.append("  " + "-" * 90)

        for row in merged.iter_rows(named=True):
            y = row["year"]
            m = row["month"]
            v2_n = row["n"] if row["n"] is not None else 0
            v2_mean = row["mean"] if row["mean"] is not None else 0
            v2_bdn = row["big_dn"] if row["big_dn"] is not None else 0
            best_n = row["n_best"] if row["n_best"] is not None else 0
            best_mean = row["mean_best"] if row["mean_best"] is not None else 0
            best_bdn = row["big_dn_best"] if row["big_dn_best"] is not None else 0

            lines.append(
                f"  {y}-{m:02d}    {v2_n:>6} {v2_mean*100:>9.2f}% {v2_bdn*100:>9.2f}%  "
                f"{best_n:>8} {best_mean*100:>11.2f}% {best_bdn*100:>11.2f}%"
            )

    # ===== 关键发现 =====
    lines.append("")
    lines.append("=" * 100)
    lines.append("五、关键发现总结")
    lines.append("=" * 100)
    lines.append("")

    v2_m = calc_metrics(v2_all)
    lines.append(f"V2 基准: n={v2_m['n']}, mean={v2_m['mean']*100:.2f}%, "
                 f"win_rate={v2_m['win_rate']*100:.2f}%, big_dn={v2_m['big_dn']*100:.2f}%")
    lines.append("")

    for name, dfx in v3_results:
        m = calc_metrics(dfx)
        delta_mean = (m["mean"] - v2_m["mean"]) * 100
        delta_bdn = (m["big_dn"] - v2_m["big_dn"]) * 100
        lines.append(
            f"{name}: n={m['n']}, mean={m['mean']*100:.2f}% (Δ{delta_mean:+.2f}%), "
            f"win_rate={m['win_rate']*100:.2f}%, big_dn={m['big_dn']*100:.2f}% (Δ{delta_bdn:+.2f}%)"
        )

    lines.append("")
    lines.append(f"最优 V3 方案: {best_v3_name} (mean={calc_metrics(best_v3_df)['mean']*100:.2f}%)")

    # ===== 写报告 =====
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已生成: {REPORT_PATH}")

    # 控制台输出关键结果
    print(f"\n整体对比 (2022-2026):")
    for name, m in overall_results:
        print(f"  {name:<25} n={m['n']:>5}  mean={m['mean']*100:>6.2f}%  "
              f"win={m['win_rate']*100:>5.2f}%  big_up={m['big_up']*100:>5.2f}%  "
              f"big_dn={m['big_dn']*100:>5.2f}%  IC={m['ic']:.4f}")

    print(f"\n最优 V3: {best_v3_name}")
    print(f"报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
