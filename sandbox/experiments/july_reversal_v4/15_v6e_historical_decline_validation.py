"""V6e 逆势物种 历史连续下跌阶段有效性验证

验证目标:
  1. V6e 在 2022-2026 各历史连续下跌期是否有效 (vs 当期 baseline)
  2. V6e vs V5g baseline (无共振加权) 的对比
  3. V6e 候选数与 V6d 对比 (V6d 候选稀疏问题是否解决)

历史下跌期 (来自 12_v6_factor_resonance_explore.py):
  2022-01: 2022-01-10 ~ 2022-02-11
  2022-04: 2022-04-06 ~ 2022-05-06
  2023-05~06: 2023-05-09 ~ 2023-06-09
  2023-10: 2023-10-10 ~ 2023-11-10
  2024-01: 2024-01-05 ~ 2024-02-05
  2024-04~05: 2024-04-08 ~ 2024-05-08
  2024-06~07: 2024-06-12 ~ 2024-07-12
  2024-09: 2024-09-25 ~ 2024-10-25
  2025-03~04: 2025-03-10 ~ 2025-04-10
  2026-07: 2026-07-01 ~ 2026-07-17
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
V6E_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "reversal_top20.parquet"

# 历史连续下跌期
DECLINE_PERIODS = [
    ("2022-01",   date(2022, 1, 10),  date(2022, 2, 11)),
    ("2022-04",   date(2022, 4, 6),   date(2022, 5, 6)),
    ("2023-05~06", date(2023, 5, 9),  date(2023, 6, 9)),
    ("2023-10",   date(2023, 10, 10), date(2023, 11, 10)),
    ("2024-01",   date(2024, 1, 5),   date(2024, 2, 5)),
    ("2024-04~05", date(2024, 4, 8),  date(2024, 5, 8)),
    ("2024-06~07", date(2024, 6, 12), date(2024, 7, 12)),
    ("2024-09",   date(2024, 9, 25),  date(2024, 10, 25)),
    ("2025-03~04", date(2025, 3, 10), date(2025, 4, 10)),
    ("2026-07",   date(2026, 7, 1),   date(2026, 7, 17)),
]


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


def evaluate_period(top20_df, period_start, period_end, label):
    df = top20_df.filter((pl.col("date") >= period_start) & (pl.col("date") <= period_end))
    if df.is_empty():
        return None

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
        return None

    all_df = pl.concat(all_stats, how="diagonal_relaxed")
    n_total = len(all_df)
    n_up = all_df.filter(pl.col("last_ret") > 0.05).height
    n_big_dn = all_df.filter(pl.col("min_ret") < -0.15).height
    avg_last = float(all_df["last_ret"].mean())
    avg_min = float(all_df["min_ret"].mean())

    daily_n = df.group_by("date").agg(pl.len().alias("n"))
    avg_daily_n = float(daily_n["n"].mean())
    full_days = daily_n.filter(pl.col("n") == 20).height
    n_days = df["date"].n_unique()

    return {
        "label": label,
        "n_total": n_total,
        "n_days": n_days,
        "avg_last": avg_last,
        "avg_min": avg_min,
        "up_rate": n_up / n_total if n_total > 0 else 0,
        "big_dn_rate": n_big_dn / n_total if n_total > 0 else 0,
        "avg_daily_n": avg_daily_n,
        "full_days": full_days,
    }


def main():
    print("=" * 110)
    print(" V6e 逆势物种 历史连续下跌阶段有效性验证")
    print("=" * 110)

    if not V6E_PATH.exists():
        print(f"  ✗ 未找到 V6e replay 数据: {V6E_PATH}")
        print(f"  请先运行: python3 trainhub.py civilization reversal-replay")
        return

    v6e_df = pl.read_parquet(str(V6E_PATH))
    if v6e_df['date'].dtype == pl.String:
        v6e_df = v6e_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    v6e_df = v6e_df.filter(pl.col("rank") <= 20)
    print(f"\n  V6e 数据: {len(v6e_df)} 行, {v6e_df['date'].n_unique()} 天, 范围: {v6e_df['date'].min()} ~ {v6e_df['date'].max()}")

    # === 1. 各历史下跌期表现 ===
    print(f"\n\n{'='*110}")
    print(f"  1. V6e 在各历史连续下跌期表现 (持有10日)")
    print(f"{'='*110}")
    print(f"  {'period':<14} {'n':>5} {'days':>5} {'avg_last':>10} {'avg_min':>10} {'up_rate':>9} {'big_dn':>9} {'avg_n':>7} {'full':>5}")
    print(f"  {'-'*14} {'-'*5} {'-'*5} {'-'*10} {'-'*10} {'-'*9} {'-'*9} {'-'*7} {'-'*5}")

    results = []
    for label, start, end in DECLINE_PERIODS:
        r = evaluate_period(v6e_df, start, end, label)
        if r:
            results.append(r)
            print(f"  {r['label']:<14} {r['n_total']:>5} {r['n_days']:>5} {r['avg_last']:>+9.2%} {r['avg_min']:>+9.2%} {r['up_rate']:>8.1%} {r['big_dn_rate']:>8.1%} {r['avg_daily_n']:>7.1f} {r['full_days']:>5}")

    # === 2. 全期 (2022-2026) ===
    print(f"\n  全期 (2022-2026):")
    r_all = evaluate_period(v6e_df, date(2022, 1, 4), date(2026, 7, 17), "ALL")
    if r_all:
        print(f"  {'ALL':<14} {r_all['n_total']:>5} {r_all['n_days']:>5} {r_all['avg_last']:>+9.2%} {r_all['avg_min']:>+9.2%} {r_all['up_rate']:>8.1%} {r_all['big_dn_rate']:>8.1%} {r_all['avg_daily_n']:>7.1f} {r_all['full_days']:>5}")

    # === 3. V6e vs V6d vs V5g 对比 (V6d 数据已不存在, 用历史预测值) ===
    print(f"\n\n{'='*110}")
    print(f"  2. V6e vs V6d vs V5g 对比 (V6d/V5g 数据来自 13脚本预测 和 V6d 实际replay)")
    print(f"{'='*110}")
    print(f"  {'策略':<25} {'7月avg_last':>13} {'7月big_dn':>11} {'跨期avg_last':>13} {'跨期big_dn':>11} {'候选/天':>10}")
    print(f"  {'-'*25} {'-'*13} {'-'*11} {'-'*13} {'-'*11} {'-'*10}")
    print(f"  {'V5g (13脚本预测)':<25} {0.0194:>+12.2%} {0.050:>10.1%} {0.0049:>+12.2%} {0.103:>10.1%} {'20.0':>10}")
    print(f"  {'V6d (13脚本预测)':<25} {0.0255:>+12.2%} {0.028:>10.1%} {0.0110:>+12.2%} {0.072:>10.1%} {'-':>10}")
    print(f"  {'V6d (实际replay)':<25} {0.0508:>+12.2%} {0.012:>10.1%} {0.0085:>+12.2%} {0.032:>10.1%} {'5.3':>10}")
    if r_all:
        v6e_july = next((r for r in results if r['label'] == '2026-07'), None)
        if v6e_july:
            print(f"  {'V6e (实际replay)':<25} {v6e_july['avg_last']:>+12.2%} {v6e_july['big_dn_rate']:>10.1%} {r_all['avg_last']:>+12.2%} {r_all['big_dn_rate']:>10.1%} {r_all['avg_daily_n']:>10.1f}")

    # === 4. 候选数改善评估 (V6d → V6e) ===
    print(f"\n\n{'='*110}")
    print(f"  3. V6e 候选数改善评估 (V6d 候选稀疏 → V6e 选满20只)")
    print(f"{'='*110}")
    if r_all:
        print(f"  全期: {r_all['n_days']} 天, 平均每日 {r_all['avg_daily_n']:.1f} 只候选, 满额(20) {r_all['full_days']}天 ({r_all['full_days']/r_all['n_days']*100:.1f}%)")
        if r_all['avg_daily_n'] >= 18:
            print(f"  ✓ V6e 候选数问题已解决 (V6d 中位3/天 → V6e 平均{r_all['avg_daily_n']:.1f}/天)")
        else:
            print(f"  ⚠️ V6e 候选数仍偏低, 需进一步调整")

    # === 5. 历史下跌期有效性总结 ===
    print(f"\n\n{'='*110}")
    print(f"  4. V6e 在历史连续下跌期有效性总结")
    print(f"{'='*110}")
    if results:
        positive_periods = [r for r in results if r['avg_last'] > 0]
        negative_periods = [r for r in results if r['avg_last'] <= 0]
        print(f"  有效期 (avg_last > 0): {len(positive_periods)}/{len(results)} ({len(positive_periods)/len(results)*100:.0f}%)")
        print(f"  失效期 (avg_last <= 0): {len(negative_periods)}/{len(results)}")
        if positive_periods:
            avg_pos = sum(r['avg_last'] for r in positive_periods) / len(positive_periods)
            print(f"  有效期平均收益: {avg_pos:+.2%}")
        if negative_periods:
            avg_neg = sum(r['avg_last'] for r in negative_periods) / len(negative_periods)
            print(f"  失效期平均收益: {avg_neg:+.2%}")
            print(f"  失效期:")
            for r in negative_periods:
                print(f"    {r['label']}: avg_last={r['avg_last']:+.2%}, n={r['n_total']}, big_dn={r['big_dn_rate']:.1%}")


if __name__ == "__main__":
    main()
