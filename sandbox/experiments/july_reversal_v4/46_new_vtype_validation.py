"""46 新 vtype 物种验证 — 用 Top IC 事件组成物种 + replay 验证

45号发现:
  基础过滤 (pre_ret<=-5% AND daily_ret>3%) 超额收益 +2.51%
  Top IC 事件 (大样本):
    d_rsi3_extreme_low__m_rsi1_extreme_high: IC=9.09%, n_hit=3252
    d_rsi2_extreme_low__m_rsi1_extreme_high: IC=9.44%, n_hit=1715
    d_rsi3_extreme_low__m_vol_extreme_high: IC=7.76%, n_hit=1774
    d_mdi_extreme_high__m_rsi1_extreme_high: IC=7.62%, n_hit=3887
    d_qd_break_up_p30__m_rsi1_extreme_high: IC=7.59%, n_hit=1677
    d_rsi3_extreme_low__m_cci_extreme_high: IC=7.16%, n_hit=3987
    d_rsi3_extreme_low__m_macd_extreme_high: IC=6.80%, n_hit=4865

新 vtype 物种设计:
  基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%
  事件集: Top IC 事件 (IC > 0.05 AND n_hit > 200)
  评分: 命中事件数 + IC 加权
  选股: 每日 top20

本脚本:
  1. 用 Top IC 事件组成新 vtype 物种
  2. replay 2022-2026 (按月分块)
  3. 对比新 vtype vs 原版 vtype vs random

输出:
  sandbox/experiments/july_reversal_v4/46_new_vtype_validation.txt
  sandbox/experiments/july_reversal_v4/46_new_vtype_top20.parquet (替换原版)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta, time as dtime
from collections import defaultdict

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# 45号 Top IC 事件 (IC > 0.05 AND n_hit > 200)
TOP_EVENTS = [
    # (factor_a, state_a, factor_b, state_b, ic)
    ("rsi3", "extreme_low", "rsi1", "extreme_high", 0.0909),   # n=3252
    ("rsi2", "extreme_low", "rsi1", "extreme_high", 0.0944),   # n=1715
    ("rsi3", "extreme_low", "vol", "extreme_high", 0.0776),    # n=1774
    ("mdi", "extreme_high", "rsi1", "extreme_high", 0.0762),   # n=3887
    ("qd", "break_up_p30", "rsi1", "extreme_high", 0.0759),    # n=1677
    ("rsi3", "extreme_low", "cci", "extreme_high", 0.0716),    # n=3987
    ("rsi3", "extreme_low", "macd", "extreme_high", 0.0680),   # n=4865
    ("rsi1", "extreme_low", "vol", "extreme_high", 0.0850),    # n=324
    ("rsi1", "extreme_low", "macd", "extreme_low", 0.0699),    # n=478
    ("rsi2", "extreme_low", "cci", "extreme_high", 0.0731),    # n=2173
]

# 所有需要的因子
DAILY_FACTORS = sorted(set([e[0] for e in TOP_EVENTS]))
MIN60_FACTORS = sorted(set([e[2] for e in TOP_EVENTS]))

# 状态 Z 值
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

ROLL_WINDOW_D = 120
ROLL_WINDOW_M = 20

WARMUP_DAYS = 400
TOP_N = 20

OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4" / "46_new_vtype_top20.parquet"
REPORT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4" / "46_new_vtype_validation.txt"

# 原版 vtype 路径 (用于对比)
OLD_VTYPE_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "vtype_top20.parquet"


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
    """加载一个 chunk 的数据 (日线 CS + 60min EOD + raw)"""
    warmup_start = start_date - timedelta(days=warmup_days)

    # 日线 CS
    cs_files = list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    daily_cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + DAILY_FACTORS)
    daily_cs = daily_cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    daily_cs = daily_cs.rename({f: f"d_{f}" for f in DAILY_FACTORS})

    # 60min EOD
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
    min60_eod = min60_eod.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    # raw
    raw_files = list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    # Join
    df = daily_cs.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.join(raw, on=["date", "symbol"], how="left")
    df = df.sort(["symbol", "date"])

    return df


def add_quantiles(df):
    """添加 rolling 分位"""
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
        ])
    return df


def daily_state_mask(factor, state):
    val = pl.col(f"d_{factor}")
    p10 = pl.col(f"_d_p10_{factor}")
    p30 = pl.col(f"_d_p30_{factor}")
    p70 = pl.col(f"_d_p70_{factor}")
    p90 = pl.col(f"_d_p90_{factor}")
    delta = pl.col(f"_d_delta_{factor}")
    prev = val.shift(1).over("symbol")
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


def min60_state_mask(factor, state):
    val = pl.col(f"m_{factor}")
    p10 = pl.col(f"_m_p10_{factor}")
    p30 = pl.col(f"_m_p30_{factor}")
    p70 = pl.col(f"_m_p70_{factor}")
    p90 = pl.col(f"_m_p90_{factor}")
    delta = pl.col(f"_m_delta_{factor}")
    prev = val.shift(1).over("symbol")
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


def compute_new_vtype_scores(df, target_dates):
    """计算新 vtype 评分

    评分 = 基础过滤 AND (sum of IC * event_hit)
    """
    # 基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_5d")
    )
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )

    # 计算每个事件的 mask
    event_cols = []
    for i, (fa, sa, fb, sb, ic) in enumerate(TOP_EVENTS):
        col_name = f"_evt_{i}"
        d_mask = daily_state_mask(fa, sa)
        m_mask = min60_state_mask(fb, sb)
        df = df.with_columns((d_mask & m_mask).cast(pl.Float32).alias(col_name))
        event_cols.append((col_name, ic))

    # 评分 = sum(IC * event_hit)
    score_expr = pl.sum_horizontal([pl.col(c) * ic for c, ic in event_cols])
    df = df.with_columns(score_expr.cast(pl.Float32).alias("final_score"))

    # 基础过滤
    df = df.filter(
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("daily_ret") > 0.03) &
        (pl.col("final_score") > 0)
    )

    # 过滤到目标日期
    target_set = set(target_dates)
    df = df.filter(pl.col("date").is_in(list(target_set)))

    return df.select(["date", "symbol", "final_score"])


def format_top20(topn_df):
    """格式化为 web 显示格式"""
    if topn_df.is_empty():
        return pl.DataFrame()

    # 加载股票名称
    try:
        from engines.universe.symbol_name_map import SymbolNameMap
        name_map = SymbolNameMap.get_name_map()
    except Exception:
        name_map = {}

    topn_df = topn_df.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias("name")
    )
    topn_df = topn_df.with_columns([
        pl.lit("SP_VTYPE_V2").alias("species_id"),
        pl.lit("vtype_v2").alias("source"),
    ])
    topn_df = topn_df.rename({"final_score": "score"})
    topn_df = topn_df.sort(["date", "score"], descending=[False, True])
    topn_df = topn_df.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").cast(pl.Int64).alias("rank")
    )
    return topn_df


def replay(start_date, end_date):
    """全量 replay (按月分块)"""
    # 转换为 date 对象
    if isinstance(start_date, str):
        start_date = date.fromisoformat(start_date)
    if isinstance(end_date, str):
        end_date = date.fromisoformat(end_date)

    # 获取所有交易日
    cs_files = list_parquet_files(start_date, end_date, CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            df = pl.read_parquet(f, columns=["date"])
            for d in df["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted(all_dates)
    if start_date:
        all_dates = [d for d in all_dates if d >= start_date]
    if end_date:
        all_dates = [d for d in all_dates if d <= end_date]

    if not all_dates:
        return pl.DataFrame()

    print(f"  Replay 范围: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)} 交易日")

    # 按月分块
    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    all_topn = []
    chunk_num = 0
    total_chunks = len(month_to_dates)

    for (y, m), dates in sorted(month_to_dates.items()):
        chunk_num += 1
        chunk_start = dates[0]
        chunk_end = dates[-1]
        print(f"  [{chunk_num}/{total_chunks}] {y}-{m:02d}: {chunk_start} ~ {chunk_end} ({len(dates)} 日)")

        try:
            df = load_chunk(chunk_start, chunk_end)
            if df.is_empty():
                continue
            df = add_quantiles(df)
            scored = compute_new_vtype_scores(df, dates)
            if not scored.is_empty():
                topn = format_top20(scored)
                if not topn.is_empty():
                    # 每日 top20
                    topn = (
                        topn.sort(["date", "score"], descending=[False, True])
                        .group_by("date", maintain_order=True)
                        .head(TOP_N)
                    )
                    all_topn.append(topn)
            del df
            import gc
            gc.collect()
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

    if not all_topn:
        return pl.DataFrame()

    result = pl.concat(all_topn, how="diagonal_relaxed")
    return result


def load_fwd_returns(start_date, end_date):
    """加载前向收益用于评估"""
    warmup_start = start_date - timedelta(days=10)
    raw_files = list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )
    return raw.select(["date", "symbol", "fwd_ret_5d"])


def evaluate(picks_df, fwd_df, label):
    """评估 picks 的 T+5d 收益"""
    if picks_df.is_empty():
        return {"label": label, "n": 0}
    joined = picks_df.join(fwd_df, on=["date", "symbol"], how="left")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())
    if joined.is_empty():
        return {"label": label, "n": 0}
    return {
        "label": label,
        "n": len(joined),
        "mean": joined.select(pl.col("fwd_ret_5d").mean()).item(),
        "median": joined.select(pl.col("fwd_ret_5d").median()).item(),
        "win_rate": joined.select((pl.col("fwd_ret_5d") > 0).mean()).item(),
        "big_up": joined.select((pl.col("fwd_ret_5d") >= 0.08).mean()).item(),
        "big_dn": joined.select((pl.col("fwd_ret_5d") <= -0.05).mean()).item(),
    }


def main():
    print("=" * 80)
    print("46 新 vtype 物种验证 — Top IC 事件组成 + replay")
    print("=" * 80)

    start_date = "2022-01-01"
    end_date = "2026-07-17"

    print(f"\n[1] 新 vtype 物种定义:")
    print(f"  基础过滤: pre_ret_5d <= -5% AND daily_ret > 3%")
    print(f"  事件数: {len(TOP_EVENTS)}")
    print(f"  事件列表:")
    for fa, sa, fb, sb, ic in TOP_EVENTS:
        print(f"    d_{fa}_{sa} × m_{fb}_{sb}: IC={ic*100:.2f}%")

    print(f"\n[2] Replay {start_date} ~ {end_date}...")
    new_picks = replay(start_date, end_date)
    print(f"\n  新 vtype picks: {len(new_picks)} 行, {new_picks['date'].n_unique()} 天")

    if new_picks.is_empty():
        print("  ERROR: 新 vtype 无 picks!")
        return

    # 保存
    new_picks.write_parquet(str(OUTPUT_PATH))
    print(f"  已保存: {OUTPUT_PATH}")

    # 评估
    print(f"\n[3] 评估对比...")
    sd = date.fromisoformat(start_date)
    ed = date.fromisoformat(end_date)
    fwd_df = load_fwd_returns(sd, ed)

    # 原版 vtype
    old_picks = pl.read_parquet(OLD_VTYPE_PATH) if OLD_VTYPE_PATH.exists() else pl.DataFrame()

    # Random 基准
    print(f"  生成 random 基准...")
    all_cs_files = list_parquet_files(sd, ed, CS_DAILY_DIR)
    all_cs = pl.read_parquet(all_cs_files, columns=["symbol", "date"])
    all_cs = all_cs.filter((pl.col("date") >= sd) & (pl.col("date") <= ed))
    all_cs = all_cs.join(fwd_df, on=["date", "symbol"], how="left")
    all_cs = all_cs.filter(pl.col("fwd_ret_5d").is_not_null())
    rng = np.random.default_rng(42)
    all_cs = all_cs.with_columns(
        pl.col("symbol").shuffle(seed=int(rng.integers(0, 2**31 - 1))).over("date").alias("_rnd_key")
    )
    random_picks = (
        all_cs.sort(["date", "_rnd_key"])
        .group_by("date", maintain_order=True)
        .head(TOP_N)
    )

    # 评估
    new_stats = evaluate(new_picks, fwd_df, "新 vtype V2")
    old_stats = evaluate(old_picks, fwd_df, "原版 vtype")
    random_stats = evaluate(random_picks, fwd_df, "Random")

    # 写报告
    print(f"\n[4] 写入报告: {REPORT_PATH}")
    lines = []
    lines.append("=" * 100)
    lines.append(" 46 新 vtype 物种验证 — Top IC 事件组成 + replay")
    lines.append("=" * 100)
    lines.append(f"分析范围: {start_date} ~ {end_date}")
    lines.append(f"Forward horizon: T+5d")
    lines.append("")

    lines.append("=" * 100)
    lines.append(" 一、新 vtype 物种定义")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  基础过滤: pre_ret_5d <= -5% (T-5 到 T 下跌 5%+) AND daily_ret > 3% (T 日反弹启动)")
    lines.append(f"  事件数: {len(TOP_EVENTS)} (IC > 0.05 AND n_hit > 200)")
    lines.append("")
    lines.append("  事件列表:")
    for fa, sa, fb, sb, ic in TOP_EVENTS:
        lines.append(f"    d_{fa}_{sa} × m_{fb}_{sb}: IC={ic*100:.2f}%")
    lines.append("")
    lines.append("  评分: sum(IC * event_hit)")
    lines.append("  选股: 每日 top20")
    lines.append("")

    lines.append("=" * 100)
    lines.append(" 二、新 vtype V2 vs 原版 vtype vs Random 整体对比")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'source':<15}  {'n':>6}  {'mean':>10}  {'median':>10}  {'win_rate':>10}  {'big_up':>10}  {'big_dn':>10}")
    lines.append("  " + "-" * 80)
    for s in [new_stats, old_stats, random_stats]:
        if s["n"] == 0:
            lines.append(f"  {s['label']:<15}  {0:>6}  {'N/A':>10}")
            continue
        lines.append(f"  {s['label']:<15}  {s['n']:>6}  {s['mean']*100:>9.2f}%  {s['median']*100:>9.2f}%  {s['win_rate']*100:>9.2f}%  {s['big_up']*100:>9.2f}%  {s['big_dn']*100:>9.2f}%")
    lines.append("")

    # 计算差异
    if new_stats["n"] > 0 and random_stats["n"] > 0:
        diff_random = new_stats["mean"] - random_stats["mean"]
        lines.append(f"  新 vtype V2 vs Random: Δmean = {diff_random*100:.2f}%")
    if new_stats["n"] > 0 and old_stats["n"] > 0:
        diff_old = new_stats["mean"] - old_stats["mean"]
        lines.append(f"  新 vtype V2 vs 原版:   Δmean = {diff_old*100:.2f}%")
    lines.append("")

    # 按月对比
    lines.append("=" * 100)
    lines.append(" 三、按月对比 (新 vtype V2 vs 原版 vs Random)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  {'月份':<10}  {'V2 mean':>10}  {'V2 n':>6}  {'原版 mean':>10}  {'原版 n':>6}  {'Random mean':>12}  {'Random n':>8}")
    lines.append("  " + "-" * 80)

    # 按月统计
    def monthly_stats(df, label):
        if df.is_empty():
            return {}
        df = df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
        return {
            row["month"]: {"n": row["n"], "mean": row["mean"]}
            for row in df.group_by("month").agg([
                pl.len().alias("n"),
                pl.col("fwd_ret_5d").mean().alias("mean"),
            ]).iter_rows(named=True)
        }

    # 需要 join fwd_ret_5d
    new_with_fwd = new_picks.join(fwd_df, on=["date", "symbol"], how="left").filter(pl.col("fwd_ret_5d").is_not_null())
    old_with_fwd = old_picks.join(fwd_df, on=["date", "symbol"], how="left").filter(pl.col("fwd_ret_5d").is_not_null())
    random_with_fwd = random_picks.join(fwd_df, on=["date", "symbol"], how="left").filter(pl.col("fwd_ret_5d").is_not_null())

    new_m = monthly_stats(new_with_fwd, "V2")
    old_m = monthly_stats(old_with_fwd, "原版")
    random_m = monthly_stats(random_with_fwd, "Random")

    all_months = sorted(set(list(new_m.keys()) + list(old_m.keys()) + list(random_m.keys())))
    for m in all_months:
        n_s = new_m.get(m, {"n": 0, "mean": None})
        o_s = old_m.get(m, {"n": 0, "mean": None})
        r_s = random_m.get(m, {"n": 0, "mean": None})
        n_mean = f"{n_s['mean']*100:.2f}%" if n_s["mean"] is not None else "N/A"
        o_mean = f"{o_s['mean']*100:.2f}%" if o_s["mean"] is not None else "N/A"
        r_mean = f"{r_s['mean']*100:.2f}%" if r_s["mean"] is not None else "N/A"
        lines.append(f"  {m:<10}  {n_mean:>10}  {n_s['n']:>6}  {o_mean:>10}  {o_s['n']:>6}  {r_mean:>12}  {r_s['n']:>8}")
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 四、总结")
    lines.append("=" * 100)
    lines.append("")
    if new_stats["n"] > 0 and old_stats["n"] > 0:
        lines.append(f"  1. 新 vtype V2: n={new_stats['n']}, mean={new_stats['mean']*100:.2f}%, win_rate={new_stats['win_rate']*100:.2f}%, big_dn={new_stats['big_dn']*100:.2f}%")
        lines.append(f"  2. 原版 vtype:  n={old_stats['n']}, mean={old_stats['mean']*100:.2f}%, win_rate={old_stats['win_rate']*100:.2f}%, big_dn={old_stats['big_dn']*100:.2f}%")
        lines.append(f"  3. Random:      n={random_stats['n']}, mean={random_stats['mean']*100:.2f}%, win_rate={random_stats['win_rate']*100:.2f}%, big_dn={random_stats['big_dn']*100:.2f}%")
        lines.append("")
        if new_stats["mean"] > old_stats["mean"]:
            lines.append(f"  ✓ 新 vtype V2 优于原版 (Δmean = {(new_stats['mean']-old_stats['mean'])*100:.2f}%)")
        else:
            lines.append(f"  ✗ 新 vtype V2 不如原版 (Δmean = {(new_stats['mean']-old_stats['mean'])*100:.2f}%)")
        if new_stats["mean"] > random_stats["mean"]:
            lines.append(f"  ✓ 新 vtype V2 优于 Random (Δmean = {(new_stats['mean']-random_stats['mean'])*100:.2f}%)")
        else:
            lines.append(f"  ✗ 新 vtype V2 不如 Random (Δmean = {(new_stats['mean']-random_stats['mean'])*100:.2f}%)")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已生成: {REPORT_PATH}")
    print(f"\n核心结论:")
    if new_stats["n"] > 0:
        print(f"  新 vtype V2: n={new_stats['n']}, mean={new_stats['mean']*100:.2f}%, big_dn={new_stats['big_dn']*100:.2f}%")
    if old_stats["n"] > 0:
        print(f"  原版 vtype:  n={old_stats['n']}, mean={old_stats['mean']*100:.2f}%, big_dn={old_stats['big_dn']*100:.2f}%")
    if random_stats["n"] > 0:
        print(f"  Random:      n={random_stats['n']}, mean={random_stats['mean']*100:.2f}%, big_dn={random_stats['big_dn']*100:.2f}%")


if __name__ == "__main__":
    main()
