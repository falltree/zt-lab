#!/usr/bin/env python3
"""
调用因子引擎计算完整的46个因子
"""

import polars as pl
import sys
from pathlib import Path
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard
from engines.factors_46 import compute_all_factors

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
    """主函数"""
    print("🚀 使用因子引擎计算完整的46个因子...")
    
    # 准备数据
    print("📊 准备数据...")
    df = prepare_data_for_factor('600000', '2025-01-02', '2026-01-05')
    df2 = prepare_data_for_factor('000001', '2025-01-02', '2026-01-05')
    
    # 合并数据
    df_combined = pl.concat([df, df2])
    
    # 使用因子引擎计算所有因子
    print("🧮 使用因子引擎计算所有因子...")
    df_factors = compute_all_factors(df_combined, 'daily')
    
    # 检查因子列表
    factor_cols = [col for col in df_factors.columns if col not in ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']]
    print(f"✓ 因子引擎计算出 {len(factor_cols)} 个因子")
    
    # 提取目标日期的数据
    target_dates = ['2025-01-02', '2026-01-05']
    
    for symbol in ['600000', '000001']:
        print(f"\n{'='*60}")
        print(f"股票 {symbol} 的所有因子值：")
        print(f"{'='*60}")
        
        symbol_data = df_factors.filter(pl.col('symbol') == symbol)
        
        for date in target_dates:
            day_data = symbol_data.filter(pl.col('date') == pl.lit(date).cast(pl.Date))
            
            if len(day_data) > 0:
                row = day_data.row(0)
                # 找到收盘价列的位置
                close_idx = day_data.columns.index('close')
                close_price = row[close_idx]
                
                print(f"\n📅 {date} (收盘价: {close_price:.2f})")
                print("-" * 60)
                
                # 显示所有因子
                for i, col in enumerate(factor_cols):
                    if col in day_data.columns:
                        idx = day_data.columns.index(col)
                        value = row[idx]
                        if value is None or (isinstance(value, float) and (value != value)):  # 检查NaN
                            print(f"  {col:>12}: {'NaN':>12}")
                        else:
                            print(f"  {col:>12}: {value:>12.4f}")
            else:
                print(f"\n⚠️  {date}: 无数据")

if __name__ == "__main__":
    main()