"""预计算全市场 ret_5d (5日收益率) 状态
====================================
用于 trainhub.py v8 评分的 ret_5d 惩罚 (避免追逐已经涨幅过大的股票)

输出: sandbox/experiments/ret_5d_state.parquet
列: symbol, date, close, close_5d_ago, ret_5d
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "ret_5d_state.parquet"


def main():
    print("=" * 80)
    print(" 预计算全市场 ret_5d (5日收益率) 状态")
    print("=" * 80)

    # 加载 2021-11 ~ 2026-07 的 raw daily close (需要5天warmup)
    print("\n  加载 raw daily close 数据...")
    raw_files = []
    for year in range(2021, 2027):
        year_dir = RAW_DAILY_DIR / f"year={year}"
        if not year_dir.exists():
            continue
        for month_dir in sorted(year_dir.glob("month=*")):
            for f in month_dir.glob("*.parquet"):
                raw_files.append(str(f))

    print(f"  找到 {len(raw_files)} 个 raw 文件")

    # 只加载 close 列以节省内存
    dfs = []
    for f in raw_files:
        try:
            df = pl.read_parquet(f, columns=["symbol", "date", "close"])
            dfs.append(df)
        except Exception as e:
            print(f"  ⚠ 读取失败 {f}: {e}")

    if not dfs:
        print("  ✗ 无数据")
        return

    raw = pl.concat(dfs, how="diagonal_relaxed")
    raw = raw.unique(subset=["symbol", "date"])
    raw = raw.sort(["symbol", "date"])
    print(f"  原始数据: {len(raw):,} 行, {raw['symbol'].n_unique()} 股票, {raw['date'].n_unique()} 天")
    print(f"  日期范围: {raw['date'].min()} ~ {raw['date'].max()}")

    # 计算 ret_5d
    print("\n  计算 ret_5d...")
    raw = raw.with_columns(
        pl.col("close").shift(5).over("symbol").alias("close_5d_ago")
    )
    raw = raw.with_columns(
        (pl.col("close") / pl.col("close_5d_ago") - 1.0).cast(pl.Float32).alias("ret_5d")
    )

    # 过滤掉 close_5d_ago 为 null 的行 (前5天)
    raw = raw.filter(pl.col("close_5d_ago").is_not_null())

    # 只保留 2022-01-04 之后的数据 (与 SMX 状态对齐)
    raw = raw.filter(pl.col("date") >= date(2022, 1, 4))

    print(f"  过滤后: {len(raw):,} 行, {raw['symbol'].n_unique()} 股票, {raw['date'].n_unique()} 天")
    print(f"  日期范围: {raw['date'].min()} ~ {raw['date'].max()}")

    # 保存
    output = raw.select(["symbol", "date", "close", "close_5d_ago", "ret_5d"])
    output.write_parquet(str(OUTPUT_PATH))
    print(f"\n  保存至: {OUTPUT_PATH}")
    print(f"  文件大小: {OUTPUT_PATH.stat().st_size / 1024 / 1024:.1f} MB")

    # 样本
    print(f"\n  样本 (最新日期):")
    latest = output["date"].max()
    print(output.filter(pl.col("date") == latest).head(5))

    print("\n  完成!")


if __name__ == "__main__":
    main()
