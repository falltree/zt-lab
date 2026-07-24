"""V5 物种 7月实际表现验证

对比 V4 vs V5 在 2026-07 月每日 top20 的实际表现:
  - 每日 top20 上榜后 10 日的 last_ret / min_ret / max_ret
  - big_dn (min_ret < -15%) 率
  - avg_last 平均收益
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
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
V5_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_top20.parquet"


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
    """获取指定日期上榜股票的未来 holding_days 日收益"""
    end_date = target_date + timedelta(days=holding_days * 2)
    raw_files = _list_parquet_files(target_date, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return None
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "high", "low", "close"])
    raw = raw.filter((pl.col("date") > target_date) & (pl.col("date") <= end_date)
                     & pl.col("symbol").is_in(symbols))
    if raw.is_empty():
        return None

    # 取上榜日收盘价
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


def evaluate_top20(top20_df, period_start, period_end, label="V5"):
    """评估指定期间 top20 的实际表现"""
    df = top20_df.filter((pl.col("date") >= period_start) & (pl.col("date") <= period_end))
    if df.is_empty():
        print(f"  {label}: 无数据")
        return None

    print(f"\n  {'='*100}")
    print(f"  {label} 表现验证 ({period_start} ~ {period_end})")
    print(f"  {'='*100}")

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

    # 按日展示
    print(f"\n  按日展示:")
    print(f"  {'date':<12} {'n':>4} {'avg_last':>10} {'avg_min':>10} {'big_dn':>8} {'up':>6}")
    print(f"  {'-'*12} {'-'*4} {'-'*10} {'-'*10} {'-'*8} {'-'*6}")
    for target_dt in sorted(all_df["date"].unique().to_list()):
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
    }


def main():
    print("=" * 100)
    print(" V5 物种 7月实际表现验证 (V5 vs V4-l baseline)")
    print("=" * 100)

    # 加载 V5 replay 结果
    v5_df = pl.read_parquet(str(V5_PATH))
    if v5_df['date'].dtype == pl.String:
        v5_df = v5_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    v5_df = v5_df.filter(pl.col("rank") <= 20)
    print(f"\n  V5 数据: {len(v5_df)} 行, {v5_df['date'].n_unique()} 天, 范围: {v5_df['date'].min()} ~ {v5_df['date'].max()}")

    # === 1. 7月表现 ===
    july_start = date(2026, 7, 1)
    july_end = date(2026, 7, 17)
    v5_july = evaluate_top20(v5_df, july_start, july_end, label="V5 (V4-l + SMX过滤+SMX平稳奖励)")

    # === 2. 全期(2022-2026)表现 ===
    all_start = date(2022, 1, 4)
    all_end = date(2026, 7, 17)
    v5_all = evaluate_top20(v5_df, all_start, all_end, label="V5 全期 (2022-2026)")

    # === 3. 对比汇总 ===
    print(f"\n\n{'='*100}")
    print(f"  V5 物种验证汇总")
    print(f"{'='*100}")
    print(f"  {'period':<25} {'n_total':>8} {'avg_last':>10} {'up_rate':>10} {'big_dn':>10}")
    print(f"  {'-'*25} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    for r in [v5_july, v5_all]:
        if r:
            print(f"  {r['label']:<25} {r['n_total']:>8} {r['avg_last']:>+9.2%} {r['up_rate']:>9.1%} {r['big_dn_rate']:>9.1%}")


if __name__ == "__main__":
    main()
