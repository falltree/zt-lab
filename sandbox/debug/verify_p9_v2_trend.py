"""P9 物种 V2 多均线趋势检测 — 收益验证

对比:
  - V2: cross_mp_top20.parquet (多均线趋势检测 MA5/10/20/30/60/135)
  - V1: cross_mp_top20_v1_baseline.parquet (close > MA20 简单过滤)
  - V0: cross_mp_top20_before_price_filter.parquet (无趋势过滤, 原始基线)

V2 改进点 (用户反馈 2026-07-08):
  "趋势的判断不能简单用收盘价来判断! 收盘价低于ma20, 不代表趋势就一定向下.
   正确做法应通过多组均线在一段时间内的相同变化来判断:
   最近几天内 ma5/ma10/ma20/ma30/ma60/ma135 超过50%都是向上的, 那么就是向上趋势."

验证维度:
  1. 按物种: V2 vs V1 avg_ret_5d, win_rate
  2. 按年: V2 vs V1 avg_ret_5d
  3. 总体: V2 vs V1 vs V0
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
V2_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet"
V1_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20_v1_baseline.parquet"
V0_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20_before_price_filter.parquet"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"


def load_close_prices(start_date, end_date):
    """从 raw daily 加载收盘价 + 前向 5 日收益"""
    months = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1

    frames = []
    for y, m in months:
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            frames.append(str(f))

    df = pl.read_parquet(frames, columns=["symbol", "date", "close"])
    df = df.sort(["symbol", "date"])
    df = df.with_columns(
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )
    return df.select(["date", "symbol", "fwd_ret_5d"])


def analyze(top20_path, closes, label):
    """分析 top20 的前向 5 日收益"""
    top20 = pl.read_parquet(str(top20_path))
    if "species_id" not in top20.columns:
        print(f"  {label}: 无 species_id 列, 跳过")
        return None

    df = top20.join(closes, on=["date", "symbol"], how="left")
    n_null = df["fwd_ret_5d"].null_count()
    n_total = len(df)

    sp_stats = df.group_by("species_id").agg(
        pl.len().alias("n_rows"),
        pl.col("fwd_ret_5d").mean().alias("avg_ret_5d"),
        pl.col("fwd_ret_5d").median().alias("med_ret_5d"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate_5d"),
    ).sort("species_id")

    overall = df.select([
        pl.len().alias("n_rows"),
        pl.col("fwd_ret_5d").mean().alias("avg_ret_5d"),
        pl.col("fwd_ret_5d").median().alias("med_ret_5d"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate_5d"),
    ])

    yearly = df.with_columns(
        pl.col("date").dt.year().alias("year")
    ).group_by("year").agg(
        pl.len().alias("n_rows"),
        pl.col("fwd_ret_5d").mean().alias("avg_ret_5d"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate_5d"),
    ).sort("year")

    print(f"\n{'='*70}")
    print(f" {label}")
    print(f"{'='*70}")
    print(f"  总行数: {n_total} (收益缺失: {n_null})")

    print(f"\n  按物种:")
    print(sp_stats)

    print(f"\n  总体:")
    print(overall)

    print(f"\n  按年:")
    print(yearly)

    return {"sp_stats": sp_stats, "overall": overall, "yearly": yearly, "df": df}


def main():
    print("加载收盘价 + 前向 5 日收益...")
    closes = load_close_prices(date(2022, 1, 1), date(2026, 7, 15))
    print(f"  收盘价: {len(closes)} 行")

    # 分析三个版本
    v0_result = analyze(V0_PATH, closes, "V0 无趋势过滤 (原始基线)")
    v1_result = analyze(V1_PATH, closes, "V1 close>MA20 简单过滤")
    v2_result = analyze(V2_PATH, closes, "V2 多均线趋势检测 (MA5/10/20/30/60/135)")

    # V2 vs V1 对比
    if v1_result and v2_result:
        print(f"\n{'='*70}")
        print(f" V2 vs V1 对比 (多均线 vs close>MA20)")
        print(f"{'='*70}")

        v1_sp = v1_result["sp_stats"].rename({"avg_ret_5d": "v1_avg", "win_rate_5d": "v1_wr", "n_rows": "v1_n"})
        v2_sp = v2_result["sp_stats"].rename({"avg_ret_5d": "v2_avg", "win_rate_5d": "v2_wr", "n_rows": "v2_n"})
        cmp = v1_sp.join(v2_sp, on="species_id", how="outer").select([
            "species_id",
            pl.col("v1_n").alias("V1_数量"),
            pl.col("v2_n").alias("V2_数量"),
            pl.col("v1_avg").alias("V1_avg_ret_5d"),
            pl.col("v2_avg").alias("V2_avg_ret_5d"),
            ((pl.col("v2_avg") - pl.col("v1_avg")) * 100).round(2).alias("变化(百分点)"),
            pl.col("v1_wr").alias("V1_win_rate"),
            pl.col("v2_wr").alias("V2_win_rate"),
        ])
        print("\n  按物种对比:")
        print(cmp)

        v1_o = v1_result["overall"].row(0, named=True)
        v2_o = v2_result["overall"].row(0, named=True)
        print(f"\n  总体对比:")
        print(f"    avg_ret_5d: {v1_o['avg_ret_5d']*100:.2f}% → {v2_o['avg_ret_5d']*100:.2f}%  (Δ{(v2_o['avg_ret_5d']-v1_o['avg_ret_5d'])*100:+.2f}%)")
        print(f"    win_rate:   {v1_o['win_rate_5d']*100:.1f}% → {v2_o['win_rate_5d']*100:.1f}%  (Δ{(v2_o['win_rate_5d']-v1_o['win_rate_5d'])*100:+.1f}%)")

        v1_y = v1_result["yearly"].rename({"avg_ret_5d": "v1_avg", "win_rate_5d": "v1_wr"})
        v2_y = v2_result["yearly"].rename({"avg_ret_5d": "v2_avg", "win_rate_5d": "v2_wr"})
        cmp_y = v1_y.join(v2_y, on="year", how="outer").select([
            "year",
            pl.col("v1_avg").alias("V1_avg_ret_5d"),
            pl.col("v2_avg").alias("V2_avg_ret_5d"),
            ((pl.col("v2_avg") - pl.col("v1_avg")) * 100).round(2).alias("变化(百分点)"),
        ])
        print(f"\n  按年对比:")
        print(cmp_y)

    # V2 vs V0 对比 (看多均线 vs 无过滤的改进)
    if v0_result and v2_result:
        print(f"\n{'='*70}")
        print(f" V2 vs V0 对比 (多均线 vs 无趋势过滤)")
        print(f"{'='*70}")

        v0_o = v0_result["overall"].row(0, named=True)
        v2_o = v2_result["overall"].row(0, named=True)
        print(f"\n  总体对比:")
        print(f"    avg_ret_5d: {v0_o['avg_ret_5d']*100:.2f}% → {v2_o['avg_ret_5d']*100:.2f}%  (Δ{(v2_o['avg_ret_5d']-v0_o['avg_ret_5d'])*100:+.2f}%)")
        print(f"    win_rate:   {v0_o['win_rate_5d']*100:.1f}% → {v2_o['win_rate_5d']*100:.1f}%  (Δ{(v2_o['win_rate_5d']-v0_o['win_rate_5d'])*100:+.1f}%)")


if __name__ == "__main__":
    main()
