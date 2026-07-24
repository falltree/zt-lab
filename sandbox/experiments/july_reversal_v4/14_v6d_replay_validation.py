"""V6d 物种实际表现验证 (replay 后)

验证 V6d 在 7月和全期 (2022-2026) 的实际 top20 表现:
  - 每日 top20 上榜后 10 日的 last_ret / min_ret / max_ret
  - big_dn (min_ret < -15%) 率
  - avg_last 平均收益
  - 7月 vs 全期对比
  - V6d vs V5g baseline (13脚本预测 vs 实际 replay)

预期 (13脚本预测):
  跨期 top20: V5g +0.49% → V6d +1.10% (改善 +0.60%), big_dn 10.3% → 7.2%
  7月 top20:  V5g +1.94% → V6d +2.55% (改善 +0.61%), big_dn 5.0% → 2.8%

候选数: V5g 24,090 → V6d 约3,729 (约15%, 部分日期可能选不满20只)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
V6D_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_top20.parquet"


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


def get_future_returns(target_date, symbols, holding_days=10):
    end_date = target_date + timedelta(days=holding_days * 2)
    raw_files = _list_parquet_files(target_date, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return None
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "high", "low", "close"])
    raw = raw.filter((pl.col("date") > target_date) & (pl.col("date") <= end_date)
                     & pl.col("symbol").is_in(symbols))
    if raw.is_empty():
        return None

    pick_files = _list_parquet_files(target_date, target_date, RAW_DAILY_DIR)
    pick_raw = pl.read_parquet(pick_files, columns=["symbol", "date", "close"])
    pick_close = pick_raw.filter(pl.col("date") == target_date).select(["symbol", "close"]).rename({"close": "pick_close"})

    raw = raw.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)
    joined = raw.join(pick_close, on="symbol", how="inner")
    if joined.is_empty():
        return None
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
    return stats.select(["symbol", "max_ret", "min_ret", "last_ret"])


def evaluate_top20(top20_df, period_start, period_end, label="V6d"):
    df = top20_df.filter((pl.col("date") >= period_start) & (pl.col("date") <= period_end))
    if df.is_empty():
        print(f"  {label}: 无数据")
        return None

    print(f"\n  {'='*100}")
    print(f"  {label} 实际 replay 表现 ({period_start} ~ {period_end})")
    print(f"  {'='*100}")
    print(f"  top20 行数: {len(df)} 行, {df['date'].n_unique()} 天")

    # 每日候选数统计 (评估V6d候选数减少的影响)
    daily_n = df.group_by("date").agg(pl.len().alias("n"))
    underfill_days = daily_n.filter(pl.col("n") < 20).height
    full_days = daily_n.filter(pl.col("n") == 20).height
    avg_n = float(daily_n["n"].mean())
    print(f"  每日候选数: 平均 {avg_n:.1f}, 满额(20) {full_days}天, 不足(<20) {underfill_days}天")

    all_stats = []
    for target_dt in sorted(df["date"].unique().to_list()):
        day_df = df.filter(pl.col("date") == target_dt)
        symbols = day_df["symbol"].to_list()
        future_stats = get_future_returns(target_dt, symbols, holding_days=10)
        if future_stats is None or future_stats.is_empty():
            continue
        future_stats = future_stats.with_columns(pl.lit(target_dt).alias("date"))
        all_stats.append(future_stats)

    if not all_stats:
        print("  无未来收益数据")
        return None

    all_df = pl.concat(all_stats, how="diagonal_relaxed")
    n_total = len(all_df)
    n_up = all_df.filter(pl.col("last_ret") > 0.05).height
    n_dn = all_df.filter(pl.col("min_ret") < -0.10).height
    n_big_dn = all_df.filter(pl.col("min_ret") < -0.15).height
    avg_last = float(all_df["last_ret"].mean())
    avg_min = float(all_df["min_ret"].mean())
    avg_max = float(all_df["max_ret"].mean())

    print(f"\n  汇总 (n={n_total}, {all_df['date'].n_unique()} 天):")
    print(f"    avg_last: {avg_last:+.2%}  (avg_max={avg_max:+.2%}, avg_min={avg_min:+.2%})")
    print(f"    up(>5%):  {n_up}/{n_total} = {n_up/n_total:.1%}")
    print(f"    dn(<-10%): {n_dn}/{n_total} = {n_dn/n_total:.1%}")
    print(f"    big_dn(<-15%): {n_big_dn}/{n_total} = {n_big_dn/n_total:.1%}")

    # 按日展示 (近20日)
    print(f"\n  按日展示 (最近20日):")
    print(f"  {'date':<12} {'n':>4} {'avg_last':>10} {'avg_min':>10} {'big_dn':>8} {'up':>6}")
    print(f"  {'-'*12} {'-'*4} {'-'*10} {'-'*10} {'-'*8} {'-'*6}")
    recent_dates = sorted(all_df["date"].unique().to_list())[-20:]
    for target_dt in recent_dates:
        day_stats = all_df.filter(pl.col("date") == target_dt)
        n = len(day_stats)
        if n == 0:
            continue
        day_avg_last = float(day_stats["last_ret"].mean())
        day_avg_min = float(day_stats["min_ret"].mean())
        day_big_dn = day_stats.filter(pl.col("min_ret") < -0.15).height
        day_up = day_stats.filter(pl.col("last_ret") > 0.05).height
        print(f"  {str(target_dt):<12} {n:>4} {day_avg_last:>+9.2%} {day_avg_min:>+9.2%} {day_big_dn:>7} {day_up:>5}")

    return {
        "label": label,
        "n_total": n_total,
        "n_days": all_df["date"].n_unique(),
        "avg_last": avg_last,
        "avg_min": avg_min,
        "avg_max": avg_max,
        "up_rate": n_up / n_total,
        "dn_rate": n_dn / n_total,
        "big_dn_rate": n_big_dn / n_total,
        "avg_daily_n": avg_n,
        "underfill_days": underfill_days,
    }


def main():
    print("=" * 100)
    print(" V6d 物种实际 replay 表现验证 (V6d = V5g + 33因子强共振硬过滤+加权)")
    print("=" * 100)

    if not V6D_PATH.exists():
        print(f"  ✗ 未找到 V6d replay 数据: {V6D_PATH}")
        print(f"  请先运行: python3 trainhub.py civilization july-reversal-replay")
        return

    v6d_df = pl.read_parquet(str(V6D_PATH))
    if v6d_df['date'].dtype == pl.String:
        v6d_df = v6d_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    v6d_df = v6d_df.filter(pl.col("rank") <= 20)
    print(f"\n  V6d 数据: {len(v6d_df)} 行, {v6d_df['date'].n_unique()} 天")
    print(f"  范围: {v6d_df['date'].min()} ~ {v6d_df['date'].max()}")

    # === 1. 7月表现 ===
    july_start = date(2026, 7, 1)
    july_end = date(2026, 7, 17)
    v6d_july = evaluate_top20(v6d_df, july_start, july_end, label="V6d 7月 (V5g+33因子强共振)")

    # === 2. 全期(2022-2026)表现 ===
    all_start = date(2022, 1, 4)
    all_end = date(2026, 7, 17)
    v6d_all = evaluate_top20(v6d_df, all_start, all_end, label="V6d 全期 (2022-2026)")

    # === 3. 对比 13脚本预测 vs 实际 replay ===
    print(f"\n\n{'='*100}")
    print(f"  V6d 验证汇总 — 13脚本预测 vs 实际 replay")
    print(f"{'='*100}")
    print(f"  {'period':<28} {'n':>6} {'avg_last':>10} {'up_rate':>10} {'big_dn':>10} {'avg_n':>8}")
    print(f"  {'-'*28} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    print(f"  {'13脚本预测-7月 V5g':<28} {'160':>6} {0.0194:>+9.2%} {'-':>10} {0.050:>9.1%} {'20.0':>8}")
    print(f"  {'13脚本预测-7月 V6d':<28} {'141':>6} {0.0255:>+9.2%} {'-':>10} {0.028:>9.1%} {'-':>8}")
    if v6d_july:
        print(f"  {'实际replay-7月 V6d':<28} {v6d_july['n_total']:>6} {v6d_july['avg_last']:>+9.2%} {v6d_july['up_rate']:>9.1%} {v6d_july['big_dn_rate']:>9.1%} {v6d_july['avg_daily_n']:>8.1f}")
    print()
    print(f"  {'13脚本预测-跨期 V5g':<28} {'3452':>6} {0.0049:>+9.2%} {'-':>10} {0.103:>9.1%} {'20.0':>8}")
    print(f"  {'13脚本预测-跨期 V6d':<28} {'1744':>6} {0.0110:>+9.2%} {'-':>10} {0.072:>9.1%} {'-':>8}")
    if v6d_all:
        print(f"  {'实际replay-跨期 V6d':<28} {v6d_all['n_total']:>6} {v6d_all['avg_last']:>+9.2%} {v6d_all['up_rate']:>9.1%} {v6d_all['big_dn_rate']:>9.1%} {v6d_all['avg_daily_n']:>8.1f}")

    # === 4. 候选数减少影响评估 ===
    print(f"\n\n{'='*100}")
    print(f"  V6d 候选数减少影响评估 (V5g 24,090 → V6d 约3,729)")
    print(f"{'='*100}")
    if v6d_all:
        print(f"  全期: {v6d_all['n_days']} 天, 平均每日 {v6d_all['avg_daily_n']:.1f} 只候选")
        print(f"  不足20只的天数: {v6d_all['underfill_days']}/{v6d_all['n_days']} ({v6d_all['underfill_days']/v6d_all['n_days']*100:.1f}%)")
        if v6d_all['avg_daily_n'] < 15:
            print(f"  ⚠️ 平均候选数偏低, 部分日期选股质量可能下降")
        else:
            print(f"  ✓ 候选数虽减少但每日仍能选出足够股票, 选股质量提升")


if __name__ == "__main__":
    main()
