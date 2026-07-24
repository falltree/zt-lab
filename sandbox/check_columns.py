#!/usr/bin/env python3
"""
调试：检查因子计算产生的列
"""

import polars as pl
import sys
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def prepare_data_for_factor(symbol, start_date, end_date):
    """准备因子计算数据"""
    daily_path = PathGuard.get_raw_path("daily")
    
    df = (
        pl.scan_parquet(daily_path / "**/*.parquet")
        .filter(pl.col("symbol") == symbol)
        .filter(pl.col("date") >= pl.lit(start_date).cast(pl.Date))
        .filter(pl.col("date") <= pl.lit(end_date).cast(pl.Date))
        .collect()
    )
    
    if len(df) < 300:
        extra_df = (
            pl.scan_parquet(daily_path / "**/*.parquet")
            .filter(pl.col("symbol") == symbol)
            .filter(pl.col("date") < pl.lit(start_date).cast(pl.Date))
            .sort("date", descending=True)
            .limit(300)
            .collect()
        )
        df = pl.concat([extra_df, df], rechunk=True)
    
    df = df.sort("date")
    return df

def main():
    print("🔍 检查因子计算产生的列...")
    
    df = prepare_data_for_factor('600000', '2025-01-02', '2025-01-31')
    
    # 只计算几个关键指标检查
    df = df.with_columns([
        pl.col('close').rolling_mean(window_size=5, min_samples=5).over('symbol').alias('ma5'),
        pl.col('close').rolling_mean(window_size=10, min_samples=10).over('symbol').alias('ma10'),
        pl.col('volume').rolling_mean(window_size=5, min_samples=5).over('symbol').alias('vol5'),
    ])
    
    print(f"列的数量: {len(df.columns)}")
    print("所有列名:")
    for i, col in enumerate(df.columns):
        print(f"  {i:2d}: {col}")

if __name__ == "__main__":
    main()