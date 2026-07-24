"""MP-Native Phase 1: 日内因子特征工程试点

核心创新: 充分利用 60min 日内 4 根 bar (10:30/11:30/14:00/15:00) 的时序结构,
计算日线无法捕捉的日内演变特征。

现有方案的局限:
  - range_v11 只取 15:00 bar 作为"另一个日线", 浪费了日内 4 bar 的演变信息
  - acos21_mp 在旧物种上嫁接 MP 事件, 物种本身仍是日线逻辑

本脚本的探索方向:
  - 对每个因子, 计算 7 个日内特征 (动量/波动/趋势/位置)
  - 试点 5 个代表性因子: rsi1, macd, k, vol, cci (覆盖 5 个因子组)
  - 时间范围: 2025-01 ~ 2026-06 (1.5 年)
  - 输出: 日内特征 wide 表 [date, symbol, 35 个日内特征列]

日内特征定义 (每个因子 7 个):
  1. intraday_mom: (bar4 - bar1) / bar1  日内总动量
  2. morning_mom: (bar2 - bar1) / bar1   上午动量
  3. afternoon_mom: (bar4 - bar3) / bar3  下午动量
  4. lunch_shift: (bar34_mean - bar12_mean) / bar12_mean  午休前后切换
  5. intraday_cv: std(bars) / mean(bars)  日内变异系数
  6. intraday_slope: 4 bar 线性回归斜率    日内趋势强度
  7. close_position: (bar4 - min) / (max - min)  收盘在日内区间的位置

用法:
  python3 sandbox/experiments/mp_native/01_intraday_features_pilot.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path
from datetime import date

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 试点因子 (覆盖 5 个因子组)
PILOT_FACTORS = ["rsi1", "macd", "k", "vol", "cci"]

# 时间范围
START_DATE = date(2025, 1, 1)
END_DATE = date(2026, 6, 30)


def load_min60_4bars(start_date: date, end_date: date,
                     factors: list) -> pl.DataFrame:
    """加载 60min CS 数据, 提取 4 根 bar 的因子值

    Returns:
        DataFrame [date, symbol, {factor}_b1, {factor}_b2, {factor}_b3, {factor}_b4, ...]
        b1=10:30, b2=11:30, b3=14:00, b4=15:00
    """
    months = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1

    frames = []
    for y, m in months:
        f = CS_MIN60_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if not f.exists():
            continue
        df = pl.read_parquet(str(f), columns=["symbol", "datetime"] + factors)
        frames.append(df)
        print(f"  加载 {y}-{m:02d}: {len(df)} 行")

    if not frames:
        return pl.DataFrame()

    m60 = pl.concat(frames, how="diagonal_relaxed")
    print(f"  合计: {len(m60)} 行, {m60['symbol'].n_unique()} symbols")

    # 提取 date 和 hour
    m60 = m60.with_columns([
        pl.col("datetime").dt.date().alias("date"),
        pl.col("datetime").dt.hour().alias("hour"),
    ])

    # 筛选 4 个 bar 的时间点
    m60 = m60.filter(pl.col("hour").is_in([10, 11, 14, 15]))

    # 给每个 bar 一个 idx
    m60 = m60.with_columns(
        pl.when(pl.col("hour") == 10).then(1)
        .when(pl.col("hour") == 11).then(2)
        .when(pl.col("hour") == 14).then(3)
        .otherwise(4).alias("bar_idx")
    )

    # 按 (symbol, date) group_by, 提取 4 bar 的因子值
    agg_exprs = []
    for f in factors:
        for bar_idx in [1, 2, 3, 4]:
            agg_exprs.append(
                pl.col(f).filter(pl.col("bar_idx") == bar_idx).first().alias(f"{f}_b{bar_idx}")
            )

    daily = m60.group_by(["symbol", "date"]).agg(agg_exprs)
    null_check_exprs = []
    for f in factors:
        for i in [1, 2, 3, 4]:
            null_check_exprs.append(pl.col(f"{f}_b{i}").is_not_null())
    daily = daily.filter(pl.all_horizontal(null_check_exprs))
    print(f"  4-bar 完整的交易日: {daily['date'].n_unique()} 天")

    return daily.sort(["date", "symbol"])


def compute_intraday_features(df: pl.DataFrame, factors: list) -> pl.DataFrame:
    """为每个因子计算 7 个日内特征

    Returns:
        在原 df 上新增 {factor}_intraday_mom, {factor}_morning_mom, ... 等列
    """
    exprs = []
    for f in factors:
        b1, b2, b3, b4 = f"{f}_b1", f"{f}_b2", f"{f}_b3", f"{f}_b4"
        morning_mean = (pl.col(b1) + pl.col(b2)) / 2
        afternoon_mean = (pl.col(b3) + pl.col(b4)) / 2
        all_mean = (pl.col(b1) + pl.col(b2) + pl.col(b3) + pl.col(b4)) / 4
        # 4 bar 的 std (population)
        var = ((pl.col(b1) - all_mean) ** 2 + (pl.col(b2) - all_mean) ** 2 +
               (pl.col(b3) - all_mean) ** 2 + (pl.col(b4) - all_mean) ** 2) / 4
        std = var.sqrt()
        bar_min = pl.min_horizontal([pl.col(b1), pl.col(b2), pl.col(b3), pl.col(b4)])
        bar_max = pl.max_horizontal([pl.col(b1), pl.col(b2), pl.col(b3), pl.col(b4)])
        bar_range = bar_max - bar_min

        # 1. 日内总动量: (b4 - b1) / b1
        exprs.append(
            ((pl.col(b4) - pl.col(b1)) / pl.col(b1).abs()).alias(f"{f}_intraday_mom")
        )
        # 2. 上午动量: (b2 - b1) / b1
        exprs.append(
            ((pl.col(b2) - pl.col(b1)) / pl.col(b1).abs()).alias(f"{f}_morning_mom")
        )
        # 3. 下午动量: (b4 - b3) / b3
        exprs.append(
            ((pl.col(b4) - pl.col(b3)) / pl.col(b3).abs()).alias(f"{f}_afternoon_mom")
        )
        # 4. 午休切换: (afternoon_mean - morning_mean) / morning_mean
        exprs.append(
            ((afternoon_mean - morning_mean) / morning_mean.abs()).alias(f"{f}_lunch_shift")
        )
        # 5. 日内变异系数: std / mean
        exprs.append(
            (std / all_mean.abs()).alias(f"{f}_intraday_cv")
        )
        # 6. 日内趋势斜率: 线性回归 (x=[1,2,3,4]) slope = cov(x,y)/var(x)
        # var(x) = 1.25 (固定), cov(x,y) = mean((x-2.5)(y-mean_y))
        # slope = cov / 1.25
        mean_y = all_mean
        cov_xy = ((1 - 2.5) * (pl.col(b1) - mean_y) + (2 - 2.5) * (pl.col(b2) - mean_y) +
                  (3 - 2.5) * (pl.col(b3) - mean_y) + (4 - 2.5) * (pl.col(b4) - mean_y)) / 4
        slope = cov_xy / 1.25
        exprs.append(slope.alias(f"{f}_intraday_slope"))
        # 7. 收盘位置: (b4 - min) / (max - min)
        exprs.append(
            pl.when(bar_range.abs() < 1e-10).then(0.5)
            .otherwise((pl.col(b4) - bar_min) / bar_range).alias(f"{f}_close_position")
        )

    return df.with_columns(exprs)


def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 1: 日内因子特征工程试点")
    print(f" 因子: {PILOT_FACTORS}")
    print(f" 时间: {START_DATE} ~ {END_DATE}")
    print(f"{'='*70}")

    print(f"\n[1/3] 加载 60min 4-bar 数据...")
    daily_4bar = load_min60_4bars(START_DATE, END_DATE, PILOT_FACTORS)
    if daily_4bar.is_empty():
        print("✗ 无数据")
        return

    print(f"\n[2/3] 计算日内特征 (7 × {len(PILOT_FACTORS)} = {7*len(PILOT_FACTORS)} 列)...")
    featured = compute_intraday_features(daily_4bar, PILOT_FACTORS)

    # 移除中间的 _b1/_b2/_b3/_b4 列, 只保留日内特征
    feature_cols = ["date", "symbol"]
    for f in PILOT_FACTORS:
        for feat in ["intraday_mom", "morning_mom", "afternoon_mom", "lunch_shift",
                     "intraday_cv", "intraday_slope", "close_position"]:
            feature_cols.append(f"{f}_{feat}")
    featured = featured.select(feature_cols)

    print(f"  最终特征表: {len(featured)} 行 × {len(featured.columns)} 列")

    # 保存
    output_path = OUTPUT_DIR / "intraday_features_pilot.parquet"
    featured.write_parquet(str(output_path))
    print(f"\n[3/3] 保存至: {output_path}")

    # 快速统计: 各特征的分布
    print(f"\n{'='*70}")
    print(f" 日内特征分布统计 (mean / std / min / max)")
    print(f"{'='*70}")
    stats = featured.select([
        pl.exclude(["date", "symbol"])
    ]).describe()
    # 只显示 mean/std/min/max 行 (polars 1.x 用 "statistic" 列名)
    stat_col = "statistic" if "statistic" in stats.columns else "describe"
    stat_rows = stats.filter(pl.col(stat_col).is_in(["mean", "std", "min", "max"]))
    print(stat_rows)

    # 显示前 3 行样本
    print(f"\n样本 (前 3 行):")
    print(featured.head(3))

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
