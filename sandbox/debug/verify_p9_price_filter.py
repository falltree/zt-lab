"""P9 物种价格方向过滤修复 — 收益验证

对比修复前后:
  - cross_mp_top20.parquet (新, 含价格方向过滤)
  - cross_mp_top20_before_price_filter.parquet (旧, 无价格方向过滤)

验证 3 个修复是否有效:
  1. SP_VOL_BREAKOUT: 排除下跌放量后收益应提升
  2. SP_TREND_VOLDRY: 排除一字板后收益应提升
  3. SP_TREND_DIP: 只在强上升通道中回撤, 收益应提升
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
NEW_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet"
OLD_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20_before_price_filter.parquet"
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
    # 前向 5 日收益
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

    # join 收益
    df = top20.join(closes, on=["date", "symbol"], how="left")
    n_null = df["fwd_ret_5d"].null_count()
    n_total = len(df)

    # 按物种统计
    sp_stats = df.group_by("species_id").agg(
        pl.len().alias("n_rows"),
        pl.col("fwd_ret_5d").mean().alias("avg_ret_5d"),
        pl.col("fwd_ret_5d").median().alias("med_ret_5d"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate_5d"),
    ).sort("species_id")

    # 总体统计
    overall = df.select([
        pl.len().alias("n_rows"),
        pl.col("fwd_ret_5d").mean().alias("avg_ret_5d"),
        pl.col("fwd_ret_5d").median().alias("med_ret_5d"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate_5d"),
    ])

    # 按年统计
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

    return {"sp_stats": sp_stats, "overall": overall, "yearly": yearly}


def main():
    print("加载收盘价 + 前向 5 日收益...")
    closes = load_close_prices(date(2022, 1, 1), date(2026, 7, 15))
    print(f"  收盘价: {len(closes)} 行")

    # 分析旧版 (修复前)
    old_result = analyze(OLD_PATH, closes, "修复前 (无价格方向过滤)")

    # 分析新版 (修复后)
    new_result = analyze(NEW_PATH, closes, "修复后 (含价格方向过滤)")

    # 对比汇总
    if old_result and new_result:
        print(f"\n{'='*70}")
        print(f" 对比汇总 (修复前 → 修复后)")
        print(f"{'='*70}")

        old_sp = old_result["sp_stats"].rename({"avg_ret_5d": "old_avg", "win_rate_5d": "old_wr"})
        new_sp = new_result["sp_stats"].rename({"avg_ret_5d": "new_avg", "win_rate_5d": "new_wr"})

        cmp = old_sp.join(new_sp, on="species_id", how="outer").select([
            "species_id",
            pl.col("old_avg").alias("旧_avg_ret_5d"),
            pl.col("new_avg").alias("新_avg_ret_5d"),
            ((pl.col("new_avg") - pl.col("old_avg")) * 100).round(2).alias("变化(百分点)"),
            pl.col("old_wr").alias("旧_win_rate"),
            pl.col("new_wr").alias("新_win_rate"),
        ])
        print("\n  按物种对比:")
        print(cmp)

        old_o = old_result["overall"].row(0, named=True)
        new_o = new_result["overall"].row(0, named=True)
        print(f"\n  总体对比:")
        print(f"    avg_ret_5d: {old_o['avg_ret_5d']*100:.2f}% → {new_o['avg_ret_5d']*100:.2f}%  (Δ{(new_o['avg_ret_5d']-old_o['avg_ret_5d'])*100:+.2f}%)")
        print(f"    win_rate:   {old_o['win_rate_5d']*100:.1f}% → {new_o['win_rate_5d']*100:.1f}%  (Δ{(new_o['win_rate_5d']-old_o['win_rate_5d'])*100:+.1f}%)")

        old_y = old_result["yearly"].rename({"avg_ret_5d": "old_avg", "win_rate_5d": "old_wr"})
        new_y = new_result["yearly"].rename({"avg_ret_5d": "new_avg", "win_rate_5d": "new_wr"})
        cmp_y = old_y.join(new_y, on="year", how="outer").select([
            "year",
            pl.col("old_avg").alias("旧_avg_ret_5d"),
            pl.col("new_avg").alias("新_avg_ret_5d"),
            ((pl.col("new_avg") - pl.col("old_avg")) * 100).round(2).alias("变化(百分点)"),
        ])
        print(f"\n  按年对比:")
        print(cmp_y)


if __name__ == "__main__":
    main()
