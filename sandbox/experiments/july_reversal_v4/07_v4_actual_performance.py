"""V4 物种 - 实际选股表现验证

验证 july_reversal_top20.parquet 中 V4 选股的实际10日前向收益
对比 V3 旧版表现
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
TOP20_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_top20.parquet"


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


def main():
    print("=" * 80)
    print(" V4 物种实际选股表现验证")
    print("=" * 80)

    top20 = pl.read_parquet(str(TOP20_PATH))
    print(f"  总行数: {len(top20):,}")
    print(f"  日期范围: {top20['date'].min()} ~ {top20['date'].max()}")
    print(f"  交易日数: {top20['date'].n_unique()}")

    # 加载raw数据用于评估
    all_dates = top20["date"].unique().to_list()
    start_d = min(all_dates)
    end_d = max(all_dates) + timedelta(days=30)
    raw_files = _list_parquet_files(start_d, end_d, RAW_DAILY_DIR)
    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "high", "low", "close"])

    # 对每个选股日, 计算10日内max/min/last收益
    results = []
    holding_days = 10
    for target_dt in sorted(all_dates):
        picks = top20.filter(pl.col("date") == target_dt).sort("rank").head(20)
        if picks.is_empty():
            continue

        # 取target_date当日close
        target_close = raw.filter(pl.col("date") == target_dt).select(["symbol", "close"]).rename({"close": "pick_close"})
        # 取未来holding_days天
        future_end = target_dt + timedelta(days=holding_days * 2)
        future = raw.filter((pl.col("date") > target_dt) & (pl.col("date") <= future_end))
        future = future.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)

        joined = picks.join(target_close, on="symbol", how="inner").join(future, on="symbol", how="inner")
        if joined.is_empty():
            continue

        joined = joined.with_columns([
            (pl.col("high") / pl.col("pick_close") - 1.0).alias("row_max"),
            (pl.col("low") / pl.col("pick_close") - 1.0).alias("row_min"),
            (pl.col("close") / pl.col("pick_close") - 1.0).alias("row_last"),
        ])
        stats = joined.group_by("symbol").agg([
            pl.col("row_max").max().alias("max_ret"),
            pl.col("row_min").min().alias("min_ret"),
            pl.col("row_last").last().alias("last_ret"),
            pl.col("date_right").count().alias("n_days"),
        ]).filter(pl.col("n_days") >= holding_days // 2)

        if stats.is_empty():
            continue

        n = len(stats)
        n_up = stats.filter(pl.col("last_ret") > 0.05).height
        n_dn = stats.filter(pl.col("min_ret") < -0.10).height
        n_big_dn = stats.filter(pl.col("min_ret") < -0.15).height
        n_big_up = stats.filter(pl.col("max_ret") > 0.15).height
        results.append({
            "date": target_dt,
            "n": n,
            "n_up": n_up,
            "n_dn": n_dn,
            "n_big_dn": n_big_dn,
            "n_big_up": n_big_up,
            "precision": n_up / n,
            "dn_rate": n_dn / n,
            "big_dn_rate": n_big_dn / n,
            "big_up_rate": n_big_up / n,
            "avg_last": stats["last_ret"].mean(),
            "avg_min": stats["min_ret"].mean(),
            "avg_max": stats["max_ret"].mean(),
        })

    df_res = pl.DataFrame(results)
    if df_res.is_empty():
        print("  无结果")
        return

    # 保存每日结果
    df_res.write_parquet(str(OUTPUT_DIR / "v4_actual_performance.parquet"))

    # 总体汇总
    print(f"\n  {'='*100}")
    print(f"  总体汇总 ({len(df_res)} 个交易日)")
    print(f"  {'='*100}")
    n_total = df_res["n"].sum()
    n_up = df_res["n_up"].sum()
    n_dn = df_res["n_dn"].sum()
    n_big_dn = df_res["n_big_dn"].sum()
    n_big_up = df_res["n_big_up"].sum()
    sum_last = (df_res["avg_last"] * df_res["n"]).sum()
    sum_min = (df_res["avg_min"] * df_res["n"]).sum()
    sum_max = (df_res["avg_max"] * df_res["n"]).sum()
    print(f"  n_total={n_total}, precision={n_up/n_total:.1%}, dn_rate={n_dn/n_total:.1%}, big_dn={n_big_dn/n_total:.1%}")
    print(f"  avg_last={sum_last/n_total:+.2%}, avg_min={sum_min/n_total:+.2%}, avg_max={sum_max/n_total:+.2%}")
    print(f"  big_up_rate={n_big_up/n_total:.1%}")

    # 按年汇总
    df_res = df_res.with_columns(pl.col("date").dt.year().alias("year"))
    print(f"\n  {'='*100}")
    print(f"  按年汇总")
    print(f"  {'='*100}")
    print(f"  {'year':<6} {'n_days':>7} {'n_total':>8} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'big_up':>8} {'avg_last':>10} {'avg_min':>10} {'avg_max':>10}")
    print(f"  {'-'*6} {'-'*7} {'-'*8} {'-'*10} {'-'*9} {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    for year in sorted(df_res["year"].unique().to_list()):
        sub = df_res.filter(pl.col("year") == year)
        n_total = sub["n"].sum()
        n_up = sub["n_up"].sum()
        n_dn = sub["n_dn"].sum()
        n_big_dn = sub["n_big_dn"].sum()
        n_big_up = sub["n_big_up"].sum()
        sum_last = (sub["avg_last"] * sub["n"]).sum()
        sum_min = (sub["avg_min"] * sub["n"]).sum()
        sum_max = (sub["avg_max"] * sub["n"]).sum()
        print(f"  {year:<6} {len(sub):>7} {n_total:>8} {n_up/n_total:>9.1%} {n_dn/n_total:>8.1%} {n_big_dn/n_total:>7.1%} {n_big_up/n_total:>7.1%} {sum_last/n_total:>+9.2%} {sum_min/n_total:>+9.2%} {sum_max/n_total:>+9.2%}")

    # 7月每日表现
    print(f"\n  {'='*100}")
    print(f"  2026年7月每日表现 (V4)")
    print(f"  {'='*100}")
    print(f"  {'date':<12} {'n':>4} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'big_up':>8} {'avg_last':>10} {'avg_min':>10} {'avg_max':>10}")
    print(f"  {'-'*12} {'-'*4} {'-'*10} {'-'*9} {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    july = df_res.filter((pl.col("year") == 2026) & (pl.col("date").dt.month() == 7)).sort("date")
    for row in july.iter_rows(named=True):
        print(f"  {str(row['date']):<12} {row['n']:>4} {row['precision']:>9.1%} {row['dn_rate']:>8.1%} {row['big_dn_rate']:>7.1%} {row['big_up_rate']:>7.1%} {row['avg_last']:>+9.2%} {row['avg_min']:>+9.2%} {row['avg_max']:>+9.2%}")

    # 7月汇总
    if not july.is_empty():
        n_total = july["n"].sum()
        n_up = july["n_up"].sum()
        n_dn = july["n_dn"].sum()
        n_big_dn = july["n_big_dn"].sum()
        n_big_up = july["n_big_up"].sum()
        sum_last = (july["avg_last"] * july["n"]).sum()
        sum_min = (july["avg_min"] * july["n"]).sum()
        sum_max = (july["avg_max"] * july["n"]).sum()
        print(f"  {'汇总':<12} {n_total:>4} {n_up/n_total:>9.1%} {n_dn/n_total:>8.1%} {n_big_dn/n_total:>7.1%} {n_big_up/n_total:>7.1%} {sum_last/n_total:>+9.2%} {sum_min/n_total:>+9.2%} {sum_max/n_total:>+9.2%}")


if __name__ == "__main__":
    main()
