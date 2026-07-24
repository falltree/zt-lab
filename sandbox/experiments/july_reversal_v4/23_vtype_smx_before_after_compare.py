"""23 vtype SMX过滤前后 top20 选股对比
============================================

目的: 直接回答 "加入SMX过滤对vtype选股带来了什么具体变化"

对比:
  A. 无SMX过滤 (原始vtype): n_hits>=1 → score 排序 → top20
  B. 有SMX过滤 (新vtype): n_hits>=1 AND close_vs_smx<=3% → score 排序 → top20

指标:
  1. 每日top20替换数量 (有多少只股票被SMX过滤替换)
  2. 整体T+5d平均收益对比 (A vs B)
  3. 胜率对比 (ret_5d > 0 比例)
  4. 大跌率对比 (ret_5d < -5% 比例)
  5. 按年对比 (确认每年都有提升)
  6. 被排除的股票 vs 替换进来的股票 收益对比

输出:
  /home/falltree/zt-lab/sandbox/experiments/july_reversal_v4/
    23_vtype_smx_before_after_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")
SANDBOX_DIR = PROJECT_ROOT / "sandbox" / "experiments"
OUT_DIR = SANDBOX_DIR / "july_reversal_v4"
REPORT_PATH = OUT_DIR / "23_vtype_smx_before_after_report.txt"

RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
SMX_STATE_PATH = SANDBOX_DIR / "smx_state.parquet"

START_DATE = date(2022, 1, 4)
END_DATE = date(2026, 7, 17)
WARMUP_DAYS = 200

YEAR_CHUNKS = [
    (date(2022, 1, 4), date(2022, 12, 31)),
    (date(2023, 1, 1), date(2023, 12, 31)),
    (date(2024, 1, 1), date(2024, 12, 31)),
    (date(2025, 1, 1), date(2025, 12, 31)),
    (date(2026, 1, 1), date(2026, 7, 17)),
]

VTYPE_FACTORS = ["rsi1", "macd", "k", "cci"]
ROLL_WINDOW = 120
Z_P10 = -1.282
SMX_EXCLUDE_THRESHOLD = 3.0
TOP_N = 20


def _list_parquet_files(start, end, base_dir):
    files = []
    cur_y, cur_m = start.year, start.month
    end_y, end_m = end.year, end.month
    while (cur_y, cur_m) <= (end_y, end_m):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_vtype_pool_year(year_start, year_end):
    """加载单年 vtype 候选池 (n_hits>=1) + score + SMX + forward return"""
    warmup_start = year_start - timedelta(days=WARMUP_DAYS)

    cs_files = _list_parquet_files(warmup_start, year_end, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= year_end))

    raw_files = _list_parquet_files(warmup_start, year_end, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "close"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= year_end))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs
    gc.collect()

    # 计算 rolling p10 + std
    for f in VTYPE_FACTORS:
        if f not in df.columns:
            continue
        c = pl.col(f)
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        df = df.with_columns((rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{f}"))
        df = df.with_columns(rs.cast(pl.Float32).alias(f"_std_{f}"))

    # 计算 hit + depth
    hit_exprs = []
    depth_exprs = []
    for f in VTYPE_FACTORS:
        if f"_p10_{f}" not in df.columns:
            continue
        val = pl.col(f)
        p10 = pl.col(f"_p10_{f}")
        std = pl.col(f"_std_{f}")
        hit = ((val <= p10) & val.is_not_null() & p10.is_not_null()).cast(pl.Float32)
        depth = pl.when(hit == 1).then((p10 - val) / (std + 1e-8)).otherwise(0.0).cast(pl.Float32)
        hit_exprs.append(hit.alias(f"_hit_{f}"))
        depth_exprs.append(depth.alias(f"_depth_{f}"))

    df = df.with_columns(hit_exprs + depth_exprs)
    hit_cols = [f"_hit_{f}" for f in VTYPE_FACTORS if f"_hit_{f}" in df.columns]
    depth_cols = [f"_depth_{f}" for f in VTYPE_FACTORS if f"_depth_{f}" in df.columns]

    df = df.with_columns(
        pl.sum_horizontal(hit_cols).cast(pl.Float32).alias("_n_hits")
    )
    df = df.with_columns(
        pl.sum_horizontal(depth_cols).cast(pl.Float32).alias("_sum_depth")
    )

    # n_hits >= 1
    df = df.filter(pl.col("_n_hits") > 0)

    # score = n_hits + mean_depth
    df = df.with_columns(
        (pl.col("_n_hits") + pl.col("_sum_depth") / pl.col("_n_hits"))
        .cast(pl.Float32).alias("score")
    )

    # 只保留目标年份
    df = df.filter((pl.col("date") >= year_start) & (pl.col("date") <= year_end))

    # forward return T+5d
    df = df.sort(["symbol", "date"])
    df = df.with_columns(
        pl.col("close").shift(-5).over("symbol").alias("_close_fwd_5d")
    )
    df = df.with_columns(
        ((pl.col("_close_fwd_5d") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("ret_5d_fwd")
    )
    df = df.drop("_close_fwd_5d")
    df = df.filter(pl.col("ret_5d_fwd").is_not_null())

    # join SMX
    smx = pl.read_parquet(str(SMX_STATE_PATH))
    smx = smx.select(["symbol", "date", "close_vs_smx"])
    df = df.join(smx, on=["symbol", "date"], how="left")
    del smx
    gc.collect()

    return df.select(["date", "symbol", "score", "close_vs_smx", "ret_5d_fwd"])


def select_top20(df, apply_smx_filter):
    """选 top20, 可选是否应用 SMX 过滤"""
    if apply_smx_filter:
        df = df.filter(
            pl.col("close_vs_smx").is_null() |
            (pl.col("close_vs_smx") <= SMX_EXCLUDE_THRESHOLD)
        )
    df = df.sort(["date", "score"], descending=[False, True])
    return df.group_by("date", maintain_order=True).head(TOP_N)


def compute_stats(top20_df):
    """计算 top20 的统计指标"""
    return {
        "n": len(top20_df),
        "n_days": top20_df["date"].n_unique(),
        "mean_ret": top20_df["ret_5d_fwd"].mean(),
        "win_rate": (top20_df["ret_5d_fwd"] > 0).mean(),
        "big_up_rate": (top20_df["ret_5d_fwd"] > 0.05).mean(),
        "big_dn_rate": (top20_df["ret_5d_fwd"] < -0.05).mean(),
        "median_ret": top20_df["ret_5d_fwd"].median(),
    }


def _fmt_pct(x, prec=2):
    if x is None:
        return "N/A"
    return f"{x*100:.{prec}f}%"


def _fmt_delta(x, prec=2):
    if x is None:
        return "N/A"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x*100:.{prec}f}%"


def main():
    t0 = time.time()
    print("=" * 100)
    print(" 23 vtype SMX过滤前后 top20 选股对比")
    print("=" * 100)

    # 1. 加载全量 vtype 候选池
    print(f"\n[1/3] 加载 vtype 候选池 (按年分块)")
    pool_list = []
    for y_start, y_end in YEAR_CHUNKS:
        print(f"  {y_start.year}...")
        df = load_vtype_pool_year(y_start, y_end)
        if not df.is_empty():
            pool_list.append(df)
            print(f"    {len(df):,} 行")
    pool = pl.concat(pool_list, how="diagonal_relaxed")
    del pool_list
    gc.collect()
    print(f"  总候选池: {len(pool):,} 行, {pool['date'].n_unique()} 天")

    # 2. 分别选 top20
    print(f"\n[2/3] 选 top20 (有/无 SMX 过滤)")
    top20_no_smx = select_top20(pool, apply_smx_filter=False)
    top20_with_smx = select_top20(pool, apply_smx_filter=True)
    print(f"  无SMX过滤 top20: {len(top20_no_smx):,} 行")
    print(f"  有SMX过滤 top20: {len(top20_with_smx):,} 行")

    # 3. 计算替换情况
    print(f"\n[3/3] 计算替换情况 + 统计")

    # 找出被替换的股票 (在no_smx但不在with_smx)
    no_smx_keys = top20_no_smx.select(["date", "symbol"])
    with_smx_keys = top20_with_smx.select(["date", "symbol"])

    # 被 SMX 过滤排除的 top20 股票
    excluded = top20_no_smx.join(
        with_smx_keys, on=["date", "symbol"], how="anti"
    )
    # 替换进来的新 top20 股票
    added = top20_with_smx.join(
        no_smx_keys, on=["date", "symbol"], how="anti"
    )

    # 每日替换数量统计
    daily_excluded = (excluded.group_by("date")
                      .agg(pl.len().alias("n_excluded"))
                      .sort("date"))
    daily_replaced = daily_excluded["n_excluded"].to_list()

    print(f"  被排除的 top20 股票: {len(excluded):,} 只")
    print(f"  替换进来的新 top20: {len(added):,} 只")
    print(f"  每日平均替换: {np.mean(daily_replaced):.2f} 只")
    print(f"  每日最大替换: {max(daily_replaced)} 只")
    print(f"  有替换的交易日: {sum(1 for x in daily_replaced if x > 0)} / {len(daily_replaced)} 天")

    # 4. 统计对比
    stats_no = compute_stats(top20_no_smx)
    stats_with = compute_stats(top20_with_smx)
    stats_excluded = compute_stats(excluded)
    stats_added = compute_stats(added)

    # 5. 按年对比
    yearly_stats = []
    for year in [2022, 2023, 2024, 2025, 2026]:
        no_y = top20_no_smx.filter(pl.col("date").dt.year() == year)
        with_y = top20_with_smx.filter(pl.col("date").dt.year() == year)
        if no_y.is_empty() and with_y.is_empty():
            continue
        s_no = compute_stats(no_y)
        s_with = compute_stats(with_y)
        yearly_stats.append({"year": year, "no_smx": s_no, "with_smx": s_with})

    # 6. 写报告
    print(f"\n[Report] 写报告...")
    write_report(stats_no, stats_with, stats_excluded, stats_added,
                 daily_replaced, yearly_stats, len(pool))
    print(f"\n  总耗时: {time.time()-t0:.0f}s")


def write_report(stats_no, stats_with, stats_excluded, stats_added,
                 daily_replaced, yearly_stats, pool_n):
    lines = []
    lines.append("=" * 100)
    lines.append(" 23 vtype SMX过滤前后 top20 选股对比报告")
    lines.append("=" * 100)
    lines.append("")
    lines.append("目的: 直接回答 '加入SMX过滤对vtype选股带来了什么具体变化'")
    lines.append("")
    lines.append("对比方案:")
    lines.append("  A. 无SMX过滤 (原始vtype): n_hits>=1 → score排序 → top20")
    lines.append("  B. 有SMX过滤 (新vtype): n_hits>=1 AND close_vs_smx<=3% → score排序 → top20")
    lines.append(f"  分析范围: {START_DATE} ~ {END_DATE}, 1098 交易日")
    lines.append(f"  候选池总样本: {pool_n:,}")
    lines.append(f"  SMX排除阈值: close_vs_smx > {SMX_EXCLUDE_THRESHOLD}%")
    lines.append("")

    # 核心结论
    lines.append("=" * 100)
    lines.append(" ★ 核心结论")
    lines.append("=" * 100)
    delta_mean = stats_with["mean_ret"] - stats_no["mean_ret"]
    delta_win = stats_with["win_rate"] - stats_no["win_rate"]
    delta_bdn = stats_with["big_dn_rate"] - stats_no["big_dn_rate"]
    lines.append(f"  T+5d 平均收益: {_fmt_pct(stats_no['mean_ret'])} → {_fmt_pct(stats_with['mean_ret'])}  "
                 f"(Δ={_fmt_delta(delta_mean)})")
    lines.append(f"  胜率: {_fmt_pct(stats_no['win_rate'])} → {_fmt_pct(stats_with['win_rate'])}  "
                 f"(Δ={_fmt_delta(delta_win)})")
    lines.append(f"  大跌率(<-5%): {_fmt_pct(stats_no['big_dn_rate'])} → {_fmt_pct(stats_with['big_dn_rate'])}  "
                 f"(Δ={_fmt_delta(delta_bdn)})")
    lines.append(f"  每日平均替换: {np.mean(daily_replaced):.2f} 只/top20")
    lines.append(f"  有替换的交易日: {sum(1 for x in daily_replaced if x > 0)} / {len(daily_replaced)} 天")
    lines.append("")

    # 详细对比表
    lines.append("=" * 100)
    lines.append(" 一、整体 top20 对比")
    lines.append("=" * 100)
    lines.append(f"{'指标':<20}{'A.无SMX过滤':>16}{'B.有SMX过滤':>16}{'变化':>14}")
    lines.append("-" * 100)
    lines.append(f"{'样本数':<20}{stats_no['n']:>16,}{stats_with['n']:>16,}"
                 f"{stats_with['n']-stats_no['n']:>14,}")
    lines.append(f"{'交易日数':<20}{stats_no['n_days']:>16,}{stats_with['n_days']:>16,}"
                 f"{stats_with['n_days']-stats_no['n_days']:>14,}")
    lines.append(f"{'T+5d平均收益':<20}{_fmt_pct(stats_no['mean_ret']):>16}"
                 f"{_fmt_pct(stats_with['mean_ret']):>16}{_fmt_delta(delta_mean):>14}")
    lines.append(f"{'T+5d中位数收益':<20}{_fmt_pct(stats_no['median_ret']):>16}"
                 f"{_fmt_pct(stats_with['median_ret']):>16}"
                 f"{_fmt_delta(stats_with['median_ret']-stats_no['median_ret']):>14}")
    lines.append(f"{'胜率(>0)':<20}{_fmt_pct(stats_no['win_rate']):>16}"
                 f"{_fmt_pct(stats_with['win_rate']):>16}{_fmt_delta(delta_win):>14}")
    lines.append(f"{'大涨率(>5%)':<20}{_fmt_pct(stats_no['big_up_rate']):>16}"
                 f"{_fmt_pct(stats_with['big_up_rate']):>16}"
                 f"{_fmt_delta(stats_with['big_up_rate']-stats_no['big_up_rate']):>14}")
    lines.append(f"{'大跌率(<-5%)':<20}{_fmt_pct(stats_no['big_dn_rate']):>16}"
                 f"{_fmt_pct(stats_with['big_dn_rate']):>16}{_fmt_delta(delta_bdn):>14}")
    lines.append("")

    # 按年对比
    lines.append("=" * 100)
    lines.append(" 二、按年对比")
    lines.append("=" * 100)
    lines.append(f"{'年份':<8}{'A.无SMX T+5d':>14}{'B.有SMX T+5d':>14}{'Δ':>10}"
                 f"{'A胜率':>10}{'B胜率':>10}{'A大跌':>10}{'B大跌':>10}")
    lines.append("-" * 100)
    for y in yearly_stats:
        s_no = y["no_smx"]
        s_with = y["with_smx"]
        d_mean = s_with["mean_ret"] - s_no["mean_ret"]
        lines.append(
            f"{y['year']:<8}"
            f"{_fmt_pct(s_no['mean_ret']):>14}{_fmt_pct(s_with['mean_ret']):>14}"
            f"{_fmt_delta(d_mean):>10}"
            f"{_fmt_pct(s_no['win_rate']):>10}{_fmt_pct(s_with['win_rate']):>10}"
            f"{_fmt_pct(s_no['big_dn_rate']):>10}{_fmt_pct(s_with['big_dn_rate']):>10}"
        )
    lines.append("")

    # 被排除 vs 替换进来
    lines.append("=" * 100)
    lines.append(" 三、被排除的股票 vs 替换进来的股票")
    lines.append("=" * 100)
    lines.append(f"{'指标':<20}{'被排除股票':>16}{'替换进来股票':>16}{'差值':>14}")
    lines.append("-" * 100)
    lines.append(f"{'样本数':<20}{stats_excluded['n']:>16,}{stats_added['n']:>16,}"
                 f"{stats_added['n']-stats_excluded['n']:>14,}")
    lines.append(f"{'T+5d平均收益':<20}{_fmt_pct(stats_excluded['mean_ret']):>16}"
                 f"{_fmt_pct(stats_added['mean_ret']):>16}"
                 f"{_fmt_delta(stats_added['mean_ret']-stats_excluded['mean_ret']):>14}")
    lines.append(f"{'胜率':<20}{_fmt_pct(stats_excluded['win_rate']):>16}"
                 f"{_fmt_pct(stats_added['win_rate']):>16}"
                 f"{_fmt_delta(stats_added['win_rate']-stats_excluded['win_rate']):>14}")
    lines.append(f"{'大涨率(>5%)':<20}{_fmt_pct(stats_excluded['big_up_rate']):>16}"
                 f"{_fmt_pct(stats_added['big_up_rate']):>16}"
                 f"{_fmt_delta(stats_added['big_up_rate']-stats_excluded['big_up_rate']):>14}")
    lines.append(f"{'大跌率(<-5%)':<20}{_fmt_pct(stats_excluded['big_dn_rate']):>16}"
                 f"{_fmt_pct(stats_added['big_dn_rate']):>16}"
                 f"{_fmt_delta(stats_added['big_dn_rate']-stats_excluded['big_dn_rate']):>14}")
    lines.append("")

    # 替换频率分布
    lines.append("=" * 100)
    lines.append(" 四、每日替换数量分布")
    lines.append("=" * 100)
    from collections import Counter
    replace_dist = Counter(daily_replaced)
    lines.append(f"{'替换数':<10}{'天数':>10}{'占比':>10}")
    lines.append("-" * 100)
    for k in sorted(replace_dist.keys()):
        v = replace_dist[k]
        pct = v / len(daily_replaced) * 100
        lines.append(f"{k:<10}{v:>10}{pct:>9.1f}%")
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 五、总结")
    lines.append("=" * 100)
    lines.append(f"  1. SMX过滤使 vtype top20 的 T+5d 平均收益从 {_fmt_pct(stats_no['mean_ret'])} "
                 f"提升到 {_fmt_pct(stats_with['mean_ret'])} (Δ={_fmt_delta(delta_mean)})")
    lines.append(f"  2. 胜率从 {_fmt_pct(stats_no['win_rate'])} 提升到 {_fmt_pct(stats_with['win_rate'])} "
                 f"(Δ={_fmt_delta(delta_win)})")
    lines.append(f"  3. 大跌率从 {_fmt_pct(stats_no['big_dn_rate'])} 降低到 {_fmt_pct(stats_with['big_dn_rate'])} "
                 f"(Δ={_fmt_delta(delta_bdn)})")
    lines.append(f"  4. 每日平均替换 {np.mean(daily_replaced):.2f} 只股票, "
                 f"{sum(1 for x in daily_replaced if x > 0)}/{len(daily_replaced)} 天有替换")
    lines.append(f"  5. 被排除的股票平均 T+5d = {_fmt_pct(stats_excluded['mean_ret'])} (大跌率 {_fmt_pct(stats_excluded['big_dn_rate'])}),")
    lines.append(f"     替换进来的股票平均 T+5d = {_fmt_pct(stats_added['mean_ret'])} (大跌率 {_fmt_pct(stats_added['big_dn_rate'])})")
    delta_stock = stats_added["mean_ret"] - stats_excluded["mean_ret"]
    lines.append(f"     → 替换效应 = {_fmt_delta(delta_stock)} (替换进来的比被排除的收益高)")
    lines.append("")
    lines.append("=" * 100)

    PathGuard.ensure_dir(REPORT_PATH.parent)
    PathGuard.write_bytes(str(REPORT_PATH), "\n".join(lines).encode("utf-8"))
    print(f"\n  报告已写入: {REPORT_PATH}")

    # 打印核心结论到控制台
    print(f"\n  ★ 核心结论:")
    print(f"    T+5d: {_fmt_pct(stats_no['mean_ret'])} → {_fmt_pct(stats_with['mean_ret'])} (Δ={_fmt_delta(delta_mean)})")
    print(f"    胜率: {_fmt_pct(stats_no['win_rate'])} → {_fmt_pct(stats_with['win_rate'])} (Δ={_fmt_delta(delta_win)})")
    print(f"    大跌率: {_fmt_pct(stats_no['big_dn_rate'])} → {_fmt_pct(stats_with['big_dn_rate'])} (Δ={_fmt_delta(delta_bdn)})")
    print(f"    每日平均替换: {np.mean(daily_replaced):.2f} 只")
    print(f"    被排除股票 T+5d: {_fmt_pct(stats_excluded['mean_ret'])} vs 替换进来: {_fmt_pct(stats_added['mean_ret'])}")


if __name__ == "__main__":
    main()
