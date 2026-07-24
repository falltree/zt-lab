"""SMX 生命线状态与各生产物种融合验证

融合策略 (3种):
  策略A (SMX过滤): 排除 smx_slope_5 < -0.5 (SMX明显向下), 剩余按原score重排取top20
  策略B (SMX重排序): adjusted = score + smx_bonus, 重排取top20
    smx_bonus: 平稳+0.2, 拐头向上+0.3, close突破SMX+0.1, 明显向下-0.3
  策略C (SMX双重确认): 仅保留 smx_flat OR smx_turning_up OR close_vs_smx>0, 按原score取top20

验证指标 (10日持有):
  avg_last, avg_min, up_rate(>5%), big_dn(<-15%), n_total, n_days

对比: 原始 vs 策略A vs 策略B vs 策略C
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
EXP_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
SMX_STATE_PATH = EXP_DIR / "smx_state.parquet"

# 各物种 top20 parquet 路径
SPECIES_FILES = {
    "v2/2.1":   "acos21_mp_top20.parquet",
    "v4":       "hunter_v4_top20.parquet",
    "v8":       "hunter_v8_top20.parquet",
    "vanguard": "vanguard_top20.parquet",
    "cross_mp": "cross_mp_top20.parquet",
    "vtype":    "vtype_top20.parquet",
    "reversal": "reversal_top20.parquet",
}

# SMX 融合策略阈值
SMX_HARD_DOWN = -0.5      # smx_slope_5 < -0.5 视为明显向下
SMX_FLAT_THR = 0.3        # abs(slope_5) <= 0.3 视为平稳
SMX_BREAK_THR = 0.0       # close_vs_smx > 0 视为突破SMX

# 融合策略加分权重
BONUS_FLAT = 0.2          # SMX平稳
BONUS_TURN_UP = 0.3       # SMX拐头向上
BONUS_BREAK = 0.1         # close突破SMX
PENALTY_HARD_DN = -0.3    # SMX明显向下

HOLDING_DAYS = 10
TOP_N = 20


def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def get_future_returns_batch(picks_df, holding_days=HOLDING_DAYS):
    """批量计算上榜股票的未来收益
    picks_df: date, symbol 列
    返回: date, symbol, max_ret, min_ret, last_ret
    """
    if picks_df.is_empty():
        return pl.DataFrame()

    all_dates = sorted(picks_df["date"].unique().to_list())
    all_syms = set(picks_df["symbol"].unique().to_list())

    # 加载从最早日期到最晚日期+holding_days*2 的 raw 数据
    start = all_dates[0]
    end = all_dates[-1] + timedelta(days=holding_days * 2)
    raw_files = _list_parquet_files(start, end, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()

    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "high", "low", "close"])
    raw = raw.filter(pl.col("symbol").is_in(list(all_syms)))

    # 取上榜日收盘价
    pick_dates = set(all_dates)
    pick_close = (
        raw.filter(pl.col("date").is_in(list(pick_dates)))
        .select(["symbol", "date", "close"])
        .rename({"close": "pick_close", "date": "pick_date"})
    )

    # 取上榜后 holding_days 的数据
    future_raw = raw.filter(pl.col("date") > start)

    # 为每只股票的每个上榜日, 取其后 holding_days 的数据
    all_stats = []
    for target_dt in all_dates:
        day_picks = picks_df.filter(pl.col("date") == target_dt)
        if day_picks.is_empty():
            continue
        day_syms = day_picks["symbol"].to_list()
        end_dt = target_dt + timedelta(days=holding_days * 2)

        day_raw = future_raw.filter(
            (pl.col("date") > target_dt)
            & (pl.col("date") <= end_dt)
            & (pl.col("symbol").is_in(day_syms))
        ).sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)

        if day_raw.is_empty():
            continue

        day_pc = pick_close.filter(
            (pl.col("pick_date") == target_dt)
            & (pl.col("symbol").is_in(day_syms))
        ).select(["symbol", "pick_close"])

        joined = day_raw.join(day_pc, on="symbol", how="inner")
        if joined.is_empty():
            continue

        joined = joined.with_columns([
            (pl.col("high") / pl.col("pick_close") - 1.0).alias("row_max_ret"),
            (pl.col("low") / pl.col("pick_close") - 1.0).alias("row_min_ret"),
            (pl.col("close") / pl.col("pick_close") - 1.0).alias("row_last_ret"),
        ])
        stats = joined.group_by("symbol").agg([
            pl.col("row_max_ret").max().alias("max_ret"),
            pl.col("row_min_ret").min().alias("min_ret"),
            pl.col("row_last_ret").last().alias("last_ret"),
            pl.col("date").count().alias("n_days"),
        ]).filter(pl.col("n_days") >= holding_days // 2)
        stats = stats.with_columns(pl.lit(target_dt).alias("date"))
        all_stats.append(stats)

    if not all_stats:
        return pl.DataFrame()

    return pl.concat(all_stats, how="diagonal_relaxed")


def apply_strategy_original(top20_df):
    """原始策略: 按 rank<=20 取"""
    return top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol", "score"])


def apply_strategy_a_filter(top20_df, smx_state):
    """策略A: 排除 SMX 明显向下 (smx_slope_5 < -0.5), 剩余按原score重排取top20"""
    df = top20_df.filter(pl.col("rank") <= TOP_N)
    df = df.join(
        smx_state.select(["date", "symbol", "smx_slope_5"]),
        on=["date", "symbol"], how="left"
    )
    # 排除 SMX 明显向下
    df = df.filter(pl.col("smx_slope_5") >= SMX_HARD_DOWN)
    # 按原 score 重排, 每日 top20
    df = df.sort(["date", "score"], descending=[False, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)
    return df.select(["date", "symbol", "score"])


def apply_strategy_b_rescore(top20_df, smx_state):
    """策略B: adjusted_score = score + smx_bonus, 重排取top20"""
    df = top20_df.filter(pl.col("rank") <= TOP_N)
    df = df.join(
        smx_state.select(["date", "symbol", "smx_slope_5", "smx_turning_up", "smx_flat", "close_vs_smx"]),
        on=["date", "symbol"], how="left"
    )
    # 计算 smx_bonus
    df = df.with_columns(
        pl.col("smx_slope_5").fill_null(0.0)
    )
    bonus = (
        pl.when(pl.col("smx_flat")).then(pl.lit(BONUS_FLAT)).otherwise(pl.lit(0.0))
        + pl.when(pl.col("smx_turning_up")).then(pl.lit(BONUS_TURN_UP)).otherwise(pl.lit(0.0))
        + pl.when(pl.col("close_vs_smx") > SMX_BREAK_THR).then(pl.lit(BONUS_BREAK)).otherwise(pl.lit(0.0))
        + pl.when(pl.col("smx_slope_5") < SMX_HARD_DOWN).then(pl.lit(PENALTY_HARD_DN)).otherwise(pl.lit(0.0))
    )
    df = df.with_columns(
        (pl.col("score") + bonus).cast(pl.Float32).alias("adjusted_score")
    )
    # 按 adjusted_score 重排, 每日 top20
    df = df.sort(["date", "adjusted_score"], descending=[False, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)
    return df.select(["date", "symbol", pl.col("adjusted_score").alias("score")])


def apply_strategy_c_confirm(top20_df, smx_state):
    """策略C: 仅保留 SMX 状态良好 (smx_flat OR smx_turning_up OR close_vs_smx>0), 按原score取top20"""
    df = top20_df.filter(pl.col("rank") <= TOP_N)
    df = df.join(
        smx_state.select(["date", "symbol", "smx_slope_5", "smx_turning_up", "smx_flat", "close_vs_smx"]),
        on=["date", "symbol"], how="left"
    )
    # 仅保留 SMX 状态良好
    good = pl.col("smx_flat") | pl.col("smx_turning_up") | (pl.col("close_vs_smx") > SMX_BREAK_THR)
    df = df.filter(good)
    # 按原 score 取 top20 (候选不足时自然少于20)
    df = df.sort(["date", "score"], descending=[False, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)
    return df.select(["date", "symbol", "score"])


def evaluate(picks_df, label):
    """评估 picks_df 的 10日持有收益"""
    if picks_df.is_empty():
        return None
    stats = get_future_returns_batch(picks_df, HOLDING_DAYS)
    if stats.is_empty():
        return None
    n_total = len(stats)
    n_up = stats.filter(pl.col("last_ret") > 0.05).height
    n_dn = stats.filter(pl.col("min_ret") < -0.10).height
    n_big_dn = stats.filter(pl.col("min_ret") < -0.15).height
    avg_last = float(stats["last_ret"].mean())
    avg_min = float(stats["min_ret"].mean())
    avg_max = float(stats["max_ret"].mean())
    n_days = stats["date"].n_unique()
    daily_n = stats.group_by("date").agg(pl.len().alias("n"))
    avg_daily_n = float(daily_n["n"].mean()) if len(daily_n) > 0 else 0

    return {
        "label": label,
        "n_total": n_total,
        "n_days": n_days,
        "avg_last": avg_last,
        "avg_min": avg_min,
        "avg_max": avg_max,
        "up_rate": n_up / n_total if n_total > 0 else 0,
        "dn_rate": n_dn / n_total if n_total > 0 else 0,
        "big_dn_rate": n_big_dn / n_total if n_total > 0 else 0,
        "avg_daily_n": avg_daily_n,
    }


def main():
    print("=" * 120)
    print(" SMX 生命线状态与各生产物种融合验证")
    print("=" * 120)

    # === 1. 加载 SMX 状态 ===
    if not SMX_STATE_PATH.exists():
        print(f"  ✗ 未找到 SMX 状态文件: {SMX_STATE_PATH}")
        print(f"  请先运行: python3 sandbox/experiments/july_reversal_v4/16_smx_state_batch_compute.py")
        return

    smx_state = pl.read_parquet(str(SMX_STATE_PATH))
    if smx_state['date'].dtype == pl.String:
        smx_state = smx_state.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    print(f"\n  SMX 状态: {len(smx_state):,} 行, {smx_state['symbol'].n_unique()} 股票, {smx_state['date'].n_unique()} 天")
    print(f"  日期范围: {smx_state['date'].min()} ~ {smx_state['date'].max()}")

    # SMX 状态分布
    print(f"\n  SMX 状态分布:")
    print(f"    smx_flat (|slope_5|<=0.3):       {smx_state.filter(pl.col('smx_flat')).height:,} ({smx_state.filter(pl.col('smx_flat')).height/len(smx_state)*100:.1f}%)")
    print(f"    smx_turning_up (拐头向上):         {smx_state.filter(pl.col('smx_turning_up')).height:,} ({smx_state.filter(pl.col('smx_turning_up')).height/len(smx_state)*100:.1f}%)")
    print(f"    smx_slope_5 < -0.5 (明显向下):     {smx_state.filter(pl.col('smx_slope_5') < SMX_HARD_DOWN).height:,} ({smx_state.filter(pl.col('smx_slope_5') < SMX_HARD_DOWN).height/len(smx_state)*100:.1f}%)")
    print(f"    close_vs_smx > 0 (突破SMX):        {smx_state.filter(pl.col('close_vs_smx') > 0).height:,} ({smx_state.filter(pl.col('close_vs_smx') > 0).height/len(smx_state)*100:.1f}%)")

    # === 2. 逐物种验证 ===
    all_results = []

    for sp_name, sp_file in SPECIES_FILES.items():
        sp_path = EXP_DIR / sp_file
        if not sp_path.exists():
            print(f"\n  ⚠ {sp_name}: 文件不存在, 跳过")
            continue

        print(f"\n\n{'='*120}")
        print(f"  物种: {sp_name}  ({sp_file})")
        print(f"{'='*120}")

        top20_df = pl.read_parquet(str(sp_path))
        if top20_df['date'].dtype == pl.String:
            top20_df = top20_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
        if "rank" not in top20_df.columns:
            print(f"  ⚠ 无 rank 列, 跳过")
            continue

        # 只保留有 SMX 状态的日期范围
        min_d = smx_state['date'].min()
        max_d = smx_state['date'].max()
        top20_df = top20_df.filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d))

        n_orig_days = top20_df.filter(pl.col("rank") <= TOP_N)["date"].n_unique()
        print(f"  数据: {len(top20_df)} 行, {n_orig_days} 天 (rank<=20)")

        if n_orig_days == 0:
            print(f"  ⚠ 无有效数据, 跳过")
            continue

        # 应用4种策略
        strategies = [
            ("原始",       apply_strategy_original),
            ("策略A(过滤)",  apply_strategy_a_filter),
            ("策略B(重排序)", apply_strategy_b_rescore),
            ("策略C(确认)",  apply_strategy_c_confirm),
        ]

        print(f"\n  {'策略':<16} {'n':>7} {'days':>6} {'avg_last':>10} {'avg_min':>10} {'avg_max':>10} {'up_rate':>9} {'big_dn':>9} {'avg_n':>7}")
        print(f"  {'-'*16} {'-'*7} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*9} {'-'*9} {'-'*7}")

        for label, fn in strategies:
            if "原始" in label:
                picks = fn(top20_df)
            else:
                picks = fn(top20_df, smx_state)

            r = evaluate(picks, f"{sp_name}_{label}")
            if r:
                all_results.append(r)
                print(f"  {label:<16} {r['n_total']:>7} {r['n_days']:>6} {r['avg_last']:>+9.2%} {r['avg_min']:>+9.2%} {r['avg_max']:>+9.2%} {r['up_rate']:>8.1%} {r['big_dn_rate']:>8.1%} {r['avg_daily_n']:>7.1f}")
            else:
                print(f"  {label:<16}  无数据")

    # === 3. 汇总报告 ===
    print(f"\n\n{'='*120}")
    print(f"  汇总: SMX 融合对各物种的影响")
    print(f"{'='*120}")

    # 按物种分组, 对比原始 vs 各策略
    species_names = sorted(set(r["label"].split("_")[0] for r in all_results))
    print(f"\n  {'物种':<12} {'策略':<16} {'n':>7} {'avg_last':>10} {'big_dn':>9} {'up_rate':>9} {'avg_n':>7}")
    print(f"  {'-'*12} {'-'*16} {'-'*7} {'-'*10} {'-'*9} {'-'*9} {'-'*7}")

    for sp in species_names:
        for r in all_results:
            if r["label"].startswith(sp + "_"):
                strat = r["label"].split("_", 1)[1]
                print(f"  {sp:<12} {strat:<16} {r['n_total']:>7} {r['avg_last']:>+9.2%} {r['big_dn_rate']:>8.1%} {r['up_rate']:>8.1%} {r['avg_daily_n']:>7.1f}")
        print()

    # === 4. 改进效果总结 ===
    print(f"{'='*120}")
    print(f"  改进效果总结 (avg_last 提升 & big_dn 降低)")
    print(f"{'='*120}")
    print(f"  {'物种':<12} {'原始avg_last':>13} {'A过滤':>10} {'B重排':>10} {'C确认':>10} {'原始big_dn':>11} {'A':>7} {'B':>7} {'C':>7}")
    print(f"  {'-'*12} {'-'*13} {'-'*10} {'-'*10} {'-'*10} {'-'*11} {'-'*7} {'-'*7} {'-'*7}")

    for sp in species_names:
        orig = next((r for r in all_results if r["label"] == f"{sp}_原始"), None)
        a = next((r for r in all_results if r["label"] == f"{sp}_策略A(过滤)"), None)
        b = next((r for r in all_results if r["label"] == f"{sp}_策略B(重排序)"), None)
        c = next((r for r in all_results if r["label"] == f"{sp}_策略C(确认)"), None)

        if not orig:
            continue
        o_last = orig["avg_last"]
        o_bdn = orig["big_dn_rate"]
        a_last = a["avg_last"] if a else 0
        b_last = b["avg_last"] if b else 0
        c_last = c["avg_last"] if c else 0
        a_bdn = a["big_dn_rate"] if a else 0
        b_bdn = b["big_dn_rate"] if b else 0
        c_bdn = c["big_dn_rate"] if c else 0

        # 标记改进
        def mark(new, orig, better_higher=True):
            if better_higher:
                return f"{new:+.2%}" + (" ✓" if new > orig else (" ✗" if new < orig else ""))
            else:
                return f"{new:.1%}" + (" ✓" if new < orig else (" ✗" if new > orig else ""))

        print(f"  {sp:<12} {o_last:>+12.2%} {mark(a_last, o_last):>10} {mark(b_last, o_last):>10} {mark(c_last, o_last):>10} {o_bdn:>10.1%} {mark(a_bdn, o_bdn, False):>7} {mark(b_bdn, o_bdn, False):>7} {mark(c_bdn, o_bdn, False):>7}")


if __name__ == "__main__":
    main()
