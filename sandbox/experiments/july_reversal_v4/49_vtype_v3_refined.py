"""49号: vtype V3 改进方案设计 — 基于48号发现的组合策略

48号核心发现:
  V3-D (负信号减分) 整体最优 mean=5.87% 但:
    - 样本太少 (n=3070, 仅V2的22%)
    - 2026年6-7月假反弹期 mean=-3.54% (比V2的-2.11%更差)
    - 极端月份不稳定 (2024-01: -12.81%, 2024-12: -11.47%)
  V3-A (回撤深度过滤) 稳定有效 mean=2.51%, 保留82%样本
  V3-C (正信号加分) 失败 (mean=0.96%, 稀释V2信号)
  V3-E (综合) 假反弹期最好 mean=-1.47% 但IC=0

49号设计思路:
  问题: V3-D用减分改变评分排序, 在极端月份反而选出差样本
  改进: 用"硬过滤"替代"减分", 保持V2评分排序, 只排除假反弹样本

V3 新方案 (4种):
  V3-F: pre_ret_20d <= -10% + neg_penalty==0 (回撤深度+负信号硬过滤)
        → 保持V2排序, 双重过滤假反弹
  V3-G: pre_ret_20d <= -10% + V2 - neg_penalty (回撤深度+负信号减分)
        → V3-A + V3-D 组合
  V3-H: neg_penalty==0 (仅负信号硬过滤, 无回撤深度)
        → 验证负信号硬过滤单独效果
  V3-I: pre_ret_20d <= -10% + V2 - 0.5*neg_penalty (回撤深度+适度减分)
        → V3-G的温和版, 避免过滤太狠

对比基准: V2 (mean=2.09%, win=52.76%, big_dn=20.11%)

输出:
  - 各方案整体 + 6-7月 + 2026年6-7月指标
  - 按月对比 V2 vs 最优V3
  - 最优方案选定 (用于替换 vtype_species.py)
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

# ============== 因子集 (与48号一致) ==============

V2_DAILY = ["rsi1", "rsi2", "rsi3", "mdi", "qd"]
V2_MIN60 = ["rsi1", "vol", "cci", "macd"]
V3_EXTRA_DAILY = ["dif", "dea", "adtm", "band_width", "sd", "adx"]
V3_EXTRA_MIN60 = ["qd"]

DAILY_FACTORS = sorted(set(V2_DAILY + V3_EXTRA_DAILY))
MIN60_FACTORS = sorted(set(V2_MIN60 + V3_EXTRA_MIN60))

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

# ============== V3 负信号 (6个, 与48号一致) ==============

V3_NEG_DAILY = [
    ("rsi3", "trend_up", 0.1569),
    ("sd", "trend_dn", 0.1431),
    ("adx", "trend_dn", 0.1315),
]
V3_NEG_MIN60 = [
    ("qd", "break_up_p30", 0.1759),
    ("rsi1", "break_up_p30", 0.1566),
    ("cci", "break_up_p30", 0.1462),
]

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
REPORT_PATH = OUTPUT_DIR / "49_vtype_v3_refined.txt"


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

    # 回撤特征
    for n in [5, 10, 20]:
        df = df.with_columns(
            ((pl.col("close") / pl.col("close").shift(n).over("symbol")) - 1.0)
            .cast(pl.Float32).alias(f"pre_ret_{n}d")
        )

    # 当日反弹
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )

    # 日线 + 60min rolling 分位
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
    """通用因子状态 mask"""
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
    """计算 V2 + 4种 V3 改进方案评分

    V3 改进方案:
      V3-F: pre_ret_20d <= -10% + neg_penalty==0 (回撤深度+负信号硬过滤)
      V3-G: pre_ret_20d <= -10% + V2 - neg_penalty (回撤深度+负信号减分)
      V3-H: neg_penalty==0 (仅负信号硬过滤)
      V3-I: pre_ret_20d <= -10% + V2 - 0.5*neg_penalty (回撤深度+适度减分)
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

    # ===== V3 负信号 mask =====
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
    df = df.with_columns(neg_penalty_expr.cast(pl.Float32).alias("neg_penalty"))

    # neg_hit_count = 负信号命中数 (用于硬过滤 neg_penalty==0 等价于 neg_hit_count==0)
    neg_hit_expr = pl.sum_horizontal([pl.col(c) for c, _ in neg_cols])
    df = df.with_columns(neg_hit_expr.cast(pl.Float32).alias("neg_hit_count"))

    # ===== 基础过滤 =====
    base_mask = (pl.col("pre_ret_5d") <= -0.05) & (pl.col("daily_ret") > 0.03)

    # 回撤深度过滤
    depth_mask = pl.col("pre_ret_20d") <= -0.10

    # 负信号硬过滤 (没有任何负信号命中)
    no_neg_mask = pl.col("neg_hit_count") == 0

    # ===== V2: 基础过滤 + v2_score > 0 =====
    df = df.with_columns((base_mask & (pl.col("v2_score") > 0)).alias("v2_valid"))
    df = df.with_columns(pl.col("v2_score").alias("v2_final_score"))

    # ===== V3-F: pre_ret_20d <= -10% + neg_penalty==0, 评分=V2 =====
    df = df.with_columns(
        (base_mask & depth_mask & no_neg_mask & (pl.col("v2_score") > 0)).alias("v3f_valid")
    )
    df = df.with_columns(pl.col("v2_score").alias("v3f_score"))

    # ===== V3-G: pre_ret_20d <= -10% + V2 - neg_penalty =====
    v3g_raw = pl.col("v2_score") - pl.col("neg_penalty")
    df = df.with_columns(
        (base_mask & depth_mask & (v3g_raw > 0)).alias("v3g_valid")
    )
    df = df.with_columns(v3g_raw.cast(pl.Float32).alias("v3g_score"))

    # ===== V3-H: neg_penalty==0 (仅负信号硬过滤), 评分=V2 =====
    df = df.with_columns(
        (base_mask & no_neg_mask & (pl.col("v2_score") > 0)).alias("v3h_valid")
    )
    df = df.with_columns(pl.col("v2_score").alias("v3h_score"))

    # ===== V3-I: pre_ret_20d <= -10% + V2 - 0.5*neg_penalty =====
    v3i_raw = pl.col("v2_score") - 0.5 * pl.col("neg_penalty")
    df = df.with_columns(
        (base_mask & depth_mask & (v3i_raw > 0)).alias("v3i_valid")
    )
    df = df.with_columns(v3i_raw.cast(pl.Float32).alias("v3i_score"))

    # T+5d 收益
    df = df.with_columns(
        ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )

    keep_cols = ["date", "symbol", "fwd_ret_5d",
                 "v2_final_score", "v3f_score", "v3g_score", "v3h_score", "v3i_score",
                 "v2_valid", "v3f_valid", "v3g_valid", "v3h_valid", "v3i_valid"]
    df = df.select(keep_cols)
    return df


def replay_topn(df: pl.DataFrame, score_col: str, valid_col: str,
                top_n: int = TOP_N) -> pl.DataFrame:
    """按每日 score_col 取 top_n (仅 valid_col=True 的样本)"""
    valid = df.filter(pl.col(valid_col) & pl.col("fwd_ret_5d").is_not_null())
    if valid.is_empty():
        return pl.DataFrame()
    valid = valid.sort(["date", score_col], descending=[False, True])
    valid = valid.group_by("date", maintain_order=True).head(top_n)
    return valid.select(["date", "symbol", "fwd_ret_5d", pl.col(score_col).alias("score")])


def calc_metrics(topn_df: pl.DataFrame) -> dict:
    """计算 top20 的评估指标"""
    if topn_df.is_empty():
        return {"n": 0, "mean": 0, "win_rate": 0, "big_up": 0, "big_dn": 0, "ic": 0,
                "n_days": 0}

    rets = topn_df["fwd_ret_5d"].to_numpy()
    n = len(rets)
    mean = float(np.mean(rets))
    win_rate = float(np.mean(rets > 0))
    big_up = float(np.mean(rets >= 0.08))
    big_dn = float(np.mean(rets <= -0.05))
    n_days = topn_df["date"].n_unique()

    scores = topn_df["score"].to_numpy()
    if len(scores) > 10 and np.std(scores) > 1e-8 and np.std(rets) > 1e-8:
        ic = float(np.corrcoef(scores, rets)[0, 1])
    else:
        ic = 0.0

    return {"n": n, "mean": mean, "win_rate": win_rate, "big_up": big_up,
            "big_dn": big_dn, "ic": ic, "n_days": n_days}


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
            pl.col("date").n_unique().alias("n_days"),
        ])
        .sort(["year", "month"])
    )


def main():
    print("=" * 100)
    print("49号: vtype V3 改进方案设计 — 基于48号发现的组合策略")
    print("=" * 100)

    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 17)

    print(f"\n分析范围: {start_date} ~ {end_date}")
    print(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    print(f"\nV2 基准 (48号): mean=2.09%, win=52.76%, big_dn=20.11%")
    print(f"\nV3 改进方案:")
    print(f"  V3-F: pre_ret_20d<=-10% + neg==0 (回撤深度+负信号硬过滤, V2评分)")
    print(f"  V3-G: pre_ret_20d<=-10% + V2-neg (回撤深度+负信号减分)")
    print(f"  V3-H: neg==0 (仅负信号硬过滤, V2评分)")
    print(f"  V3-I: pre_ret_20d<=-10% + V2-0.5*neg (回撤深度+适度减分)")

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

    v2_list, v3f_list, v3g_list, v3h_list, v3i_list = [], [], [], [], []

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

            for score_col, valid_col, out_list in [
                ("v2_final_score", "v2_valid", v2_list),
                ("v3f_score", "v3f_valid", v3f_list),
                ("v3g_score", "v3g_valid", v3g_list),
                ("v3h_score", "v3h_valid", v3h_list),
                ("v3i_score", "v3i_valid", v3i_list),
            ]:
                top = replay_topn(scored, score_col, valid_col)
                if not top.is_empty():
                    out_list.append(top)

            del df, scored
            gc.collect()
        except Exception as e:
            print(f"    ERROR {yr}-{mo}: {e}")
            continue

    print(f"\n合并所有chunk...")
    v2_all = pl.concat(v2_list, how="diagonal_relaxed") if v2_list else pl.DataFrame()
    v3f_all = pl.concat(v3f_list, how="diagonal_relaxed") if v3f_list else pl.DataFrame()
    v3g_all = pl.concat(v3g_list, how="diagonal_relaxed") if v3g_list else pl.DataFrame()
    v3h_all = pl.concat(v3h_list, how="diagonal_relaxed") if v3h_list else pl.DataFrame()
    v3i_all = pl.concat(v3i_list, how="diagonal_relaxed") if v3i_list else pl.DataFrame()

    # ===== 整体指标对比 =====
    print(f"\n{'='*100}")
    print("整体指标对比 (2022-01-01 ~ 2026-07-17)")
    print(f"{'='*100}")

    schemes = [
        ("V2 (基准)", v2_all),
        ("V3-F (深度+硬过滤)", v3f_all),
        ("V3-G (深度+减分)", v3g_all),
        ("V3-H (仅硬过滤)", v3h_all),
        ("V3-I (深度+适度减分)", v3i_all),
    ]

    lines = []
    lines.append("=" * 100)
    lines.append("49号: vtype V3 改进方案设计 — 基于48号发现的组合策略")
    lines.append("=" * 100)
    lines.append(f"分析范围: {start_date} ~ {end_date}")
    lines.append(f"基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    lines.append("")
    lines.append("V3 改进方案:")
    lines.append("  V3-F: pre_ret_20d<=-10% + neg_penalty==0 (回撤深度+负信号硬过滤, V2评分)")
    lines.append("  V3-G: pre_ret_20d<=-10% + V2-neg_penalty (回撤深度+负信号减分)")
    lines.append("  V3-H: neg_penalty==0 (仅负信号硬过滤, V2评分)")
    lines.append("  V3-I: pre_ret_20d<=-10% + V2-0.5*neg_penalty (回撤深度+适度减分)")
    lines.append("")
    lines.append("=" * 100)
    lines.append("一、整体指标对比 (2022-01-01 ~ 2026-07-17)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'方案':<25} {'n':>8} {'days':>6} {'mean':>10} {'win_rate':>10} "
                 f"{'big_up':>10} {'big_dn':>10} {'IC':>10}")
    lines.append("  " + "-" * 100)

    overall_results = []
    for name, dfx in schemes:
        m = calc_metrics(dfx)
        overall_results.append((name, m))
        lines.append(
            f"  {name:<25} {m['n']:>8} {m['n_days']:>6} {m['mean']*100:>9.2f}% "
            f"{m['win_rate']*100:>9.2f}% {m['big_up']*100:>9.2f}% "
            f"{m['big_dn']*100:>9.2f}% {m['ic']:>9.4f}"
        )

    # ===== 6-7月指标对比 =====
    lines.append("")
    lines.append("=" * 100)
    lines.append("二、6-7月指标对比 (假反弹重灾区, 2022~2026 所有6-7月)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'方案':<25} {'n':>8} {'mean':>10} {'win_rate':>10} "
                 f"{'big_up':>10} {'big_dn':>10}")
    lines.append("  " + "-" * 80)

    for name, dfx in schemes:
        if dfx.is_empty():
            lines.append(f"  {name:<25} {'无数据':>8}")
            continue
        df_junjul = dfx.filter(pl.col("date").dt.month().is_in([6, 7]))
        m = calc_metrics(df_junjul)
        lines.append(
            f"  {name:<25} {m['n']:>8} {m['mean']*100:>9.2f}% "
            f"{m['win_rate']*100:>9.2f}% {m['big_up']*100:>9.2f}% "
            f"{m['big_dn']*100:>9.2f}%"
        )

    # ===== 2026年6-7月指标对比 =====
    lines.append("")
    lines.append("=" * 100)
    lines.append("三、2026年6-7月指标对比 (本次假反弹集中期)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'方案':<25} {'n':>8} {'mean':>10} {'win_rate':>10} "
                 f"{'big_up':>10} {'big_dn':>10}")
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
            f"  {name:<25} {m['n']:>8} {m['mean']*100:>9.2f}% "
            f"{m['win_rate']*100:>9.2f}% {m['big_up']*100:>9.2f}% "
            f"{m['big_dn']*100:>9.2f}%"
        )

    # ===== 按年统计 =====
    lines.append("")
    lines.append("=" * 100)
    lines.append("四、按年统计")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'方案':<25} {'年':>6} {'n':>8} {'mean':>10} {'win_rate':>10} {'big_dn':>10}")
    lines.append("  " + "-" * 80)

    for name, dfx in schemes:
        if dfx.is_empty():
            continue
        yearly = (
            dfx.with_columns(pl.col("date").dt.year().alias("year"))
            .group_by("year")
            .agg([
                pl.len().alias("n"),
                pl.col("fwd_ret_5d").mean().alias("mean"),
                (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate"),
                (pl.col("fwd_ret_5d") <= -0.05).mean().alias("big_dn"),
            ])
            .sort("year")
        )
        for row in yearly.iter_rows(named=True):
            lines.append(
                f"  {name:<25} {row['year']:>6} {row['n']:>8} "
                f"{row['mean']*100:>9.2f}% {row['win_rate']*100:>9.2f}% "
                f"{row['big_dn']*100:>9.2f}%"
            )
        lines.append("")

    # ===== 按月对比 V2 vs 最优V3 =====
    v3_results = [
        ("V3-F", v3f_all),
        ("V3-G", v3g_all),
        ("V3-H", v3h_all),
        ("V3-I", v3i_all),
    ]
    # 综合评分: mean高 + big_dn低 + n_days多 (覆盖率)
    def composite_score(m):
        # 综合分 = mean * 100 - big_dn * 50 + n_days / 100
        return m["mean"] * 100 - m["big_dn"] * 50 + m["n_days"] / 100

    best_v3_name, best_v3_df = max(
        v3_results, key=lambda x: composite_score(calc_metrics(x[1]))
    )

    lines.append("=" * 100)
    lines.append(f"五、按月对比 V2 vs {best_v3_name} (综合最优V3)")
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
    lines.append("六、关键发现总结")
    lines.append("=" * 100)
    lines.append("")

    v2_m = calc_metrics(v2_all)
    lines.append(f"V2 基准: n={v2_m['n']}, days={v2_m['n_days']}, mean={v2_m['mean']*100:.2f}%, "
                 f"win={v2_m['win_rate']*100:.2f}%, big_dn={v2_m['big_dn']*100:.2f}%, IC={v2_m['ic']:.4f}")
    lines.append("")

    for name, dfx in v3_results:
        m = calc_metrics(dfx)
        delta_mean = (m["mean"] - v2_m["mean"]) * 100
        delta_bdn = (m["big_dn"] - v2_m["big_dn"]) * 100
        delta_days = m["n_days"] - v2_m["n_days"]
        lines.append(
            f"{name}: n={m['n']}, days={m['n_days']} (Δ{delta_days:+d}), "
            f"mean={m['mean']*100:.2f}% (Δ{delta_mean:+.2f}%), "
            f"win={m['win_rate']*100:.2f}%, big_dn={m['big_dn']*100:.2f}% (Δ{delta_bdn:+.2f}%), "
            f"IC={m['ic']:.4f}"
        )

    lines.append("")
    lines.append(f"综合最优 V3 方案: {best_v3_name}")
    bm = calc_metrics(best_v3_df)
    lines.append(f"  mean={bm['mean']*100:.2f}%, win={bm['win_rate']*100:.2f}%, "
                 f"big_dn={bm['big_dn']*100:.2f}%, days={bm['n_days']}, IC={bm['ic']:.4f}")

    # ===== 写报告 =====
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已生成: {REPORT_PATH}")

    # 控制台输出
    print(f"\n整体对比 (2022-2026):")
    for name, m in overall_results:
        print(f"  {name:<25} n={m['n']:>5}  days={m['n_days']:>4}  mean={m['mean']*100:>6.2f}%  "
              f"win={m['win_rate']*100:>5.2f}%  big_up={m['big_up']*100:>5.2f}%  "
              f"big_dn={m['big_dn']*100:>5.2f}%  IC={m['ic']:.4f}")

    print(f"\n综合最优 V3: {best_v3_name}")
    print(f"报告: {REPORT_PATH}")


if __name__ == "__main__":
    main()
