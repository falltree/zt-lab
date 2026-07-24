"""批量计算全市场 SMX 生命线状态 (2022-2026)

为 SMX 融合验证提供基础数据。
输出: sandbox/experiments/smx_state.parquet
  列: symbol, date, smx, smx_slope_5, smx_slope_3, close_vs_smx,
      smx_turning_up, smx_flat, smx_slope_prev_5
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

from sandbox.experiments.reversal_species import (
    add_smx, WARMUP_DAYS, RAW_DAILY_DIR, _list_parquet_files,
)

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "smx_state.parquet"

# 目标日期范围
START_DATE = date(2022, 1, 4)
END_DATE = date(2026, 7, 17)
WARMUP_START = START_DATE - timedelta(days=WARMUP_DAYS)  # ~2021-06


def main():
    t0 = time.time()
    print("=" * 80)
    print(" 批量计算全市场 SMX 生命线状态")
    print("=" * 80)
    print(f"  目标范围: {START_DATE} ~ {END_DATE}")
    print(f"  Warmup 起点: {WARMUP_START}")

    # === 1. 分年加载 raw daily (控制内存) ===
    print(f"\n  [1/3] 加载 raw daily 数据...")
    all_dfs = []
    for yr in range(2021, 2027):
        yr_start = date(yr, 1, 1)
        yr_end = date(yr, 12, 31)
        if yr_end < WARMUP_START or yr_start > END_DATE:
            continue
        files = _list_parquet_files(yr_start, yr_end, RAW_DAILY_DIR)
        if not files:
            continue
        df_yr = pl.read_parquet(
            files,
            columns=["symbol", "date", "open", "high", "low", "close"],
        )
        df_yr = df_yr.filter(
            (pl.col("date") >= WARMUP_START) & (pl.col("date") <= END_DATE)
        )
        print(f"    {yr}: {len(df_yr):,} 行, {df_yr['symbol'].n_unique()} 股票")
        all_dfs.append(df_yr)

    df = pl.concat(all_dfs, how="diagonal_relaxed")
    del all_dfs
    gc.collect()
    print(f"  合计: {len(df):,} 行, {df['symbol'].n_unique()} 股票")

    # === 2. 计算 SMX 生命线 ===
    print(f"\n  [2/3] 计算 SMX 生命线 (耗时较长)...")
    t1 = time.time()
    df = add_smx(df)
    print(f"  SMX 计算完成, 耗时 {time.time()-t1:.0f}s")

    # === 3. 计算 SMX 状态特征 ===
    print(f"\n  [3/3] 计算 SMX 状态特征...")
    df = df.sort(["symbol", "date"])
    df = df.with_columns([
        pl.col("_smx_slope_5").shift(1).over("symbol").alias("_smx_slope_5_prev"),
    ])
    # smx_turning_up: 前一日 slope_5 < 0, 当日 slope_5 > 0 (SMX 拐头向上)
    df = df.with_columns(
        (
            (pl.col("_smx_slope_5_prev") < 0)
            & (pl.col("_smx_slope_5") > 0)
        ).alias("smx_turning_up")
    )
    # smx_flat: abs(slope_5) <= 0.3 (SMX 平稳)
    df = df.with_columns(
        (pl.col("_smx_slope_5").abs() <= 0.3).alias("smx_flat")
    )
    # smx_turning_dn: 前一日 slope_5 > 0, 当日 slope_5 < 0 (SMX 拐头向下)
    df = df.with_columns(
        (
            (pl.col("_smx_slope_5_prev") > 0)
            & (pl.col("_smx_slope_5") < 0)
        ).alias("smx_turning_dn")
    )

    # 只保留目标日期范围
    df = df.filter((pl.col("date") >= START_DATE) & (pl.col("date") <= END_DATE))

    # 选择输出列
    result = df.select([
        "symbol", "date",
        pl.col("smx").cast(pl.Float32).alias("smx"),
        pl.col("_smx_slope_5").cast(pl.Float32).alias("smx_slope_5"),
        pl.col("_smx_slope_3").cast(pl.Float32).alias("smx_slope_3"),
        pl.col("_smx_slope_5_prev").cast(pl.Float32).alias("smx_slope_5_prev"),
        pl.col("_close_vs_smx").cast(pl.Float32).alias("close_vs_smx"),
        "smx_turning_up",
        "smx_turning_dn",
        "smx_flat",
    ])

    result = result.sort(["symbol", "date"])
    result.write_parquet(str(OUTPUT_PATH))

    print(f"\n  已保存: {OUTPUT_PATH}")
    print(f"    行数: {len(result):,}")
    print(f"    股票数: {result['symbol'].n_unique()}")
    print(f"    日期范围: {result['date'].min()} ~ {result['date'].max()}")
    print(f"    日期数: {result['date'].n_unique()}")
    print(f"  总耗时: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
