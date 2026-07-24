#!/usr/bin/env python3
"""
调试因子数量问题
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
    print("🔍 调试因子数量问题...")
    
    # 准备数据
    df = prepare_data_for_factor('600000', '2025-01-02', '2025-01-31')
    
    # 计算几个关键因子
    df = df.with_columns([
        pl.col('close').rolling_mean(window_size=5, min_samples=5).over('symbol').alias('ma5'),
        pl.col('close').rolling_mean(window_size=10, min_samples=10).over('symbol').alias('ma10'),
        pl.col('volume').rolling_mean(window_size=5, min_samples=5).over('symbol').alias('vol5'),
    ])
    
    # 检查最终的几个因子名称
    test_factor_cols = ['symbol', 'date', 'close', 'ma5', 'ma10', 'vol5']
    df_final = df.select(test_factor_cols)
    
    print(f"选择后的列数: {len(df_final.columns)}")
    print("最终的列:")
    for i, col in enumerate(df_final.columns):
        print(f"  {i}: {col}")

if __name__ == "__main__":
    main()