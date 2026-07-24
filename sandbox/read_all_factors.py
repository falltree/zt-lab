#!/usr/bin/env python3
"""
直接读取因子缓存中的46个因子值
"""

import polars as pl
import sys
from pathlib import Path
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def read_factor_values():
    """读取因子缓存中的所有46个因子值"""
    print("📖 读取因子缓存中的46个因子值...")
    
    # 读取因子缓存
    factor_path = PathGuard.get_factor_path("daily")
    
    # 扫描所有因子文件
    df = (
        pl.scan_parquet(factor_path / "**/*.parquet")
        .collect()
    )
    
    print(f"✓ 读取了 {len(df)} 条因子数据")
    
    # 检查所有因子列
    factor_cols = [col for col in df.columns if col not in ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']]
    print(f"✓ 找到 {len(factor_cols)} 个因子列")
    
    # 显示所有因子列名
    print("\n📊 所有因子列名:")
    for i, col in enumerate(factor_cols):
        print(f"  {i+1:2d}: {col}")
    
    # 提取目标股票的数据
    target_symbols = ['600000', '000001']
    target_dates = ['2025-01-02', '2026-01-05']
    
    for symbol in target_symbols:
        print(f"\n{'='*80}")
        print(f"股票 {symbol} 的因子值：")
        print(f"{'='*80}")
        
        symbol_data = df.filter(pl.col('symbol') == symbol)
        
        for date in target_dates:
            day_data = symbol_data.filter(pl.col('date') == pl.lit(date).cast(pl.Date))
            
            if len(day_data) > 0:
                row = day_data.row(0)
                close_idx = day_data.columns.index('close')
                close_price = row[close_idx]
                
                print(f"\n📅 {date} (收盘价: {close_price:.2f})")
                print("-" * 80)
                
                # 显示所有46个因子的值
                for col in factor_cols:
                    if col in day_data.columns:
                        idx = day_data.columns.index(col)
                        value = row[idx]
                        if value is None or (isinstance(value, float) and (value != value)):
                            print(f"  {col:>12}: {'NaN':>12}")
                        else:
                            print(f"  {col:>12}: {value:>12.4f}")
            else:
                print(f"\n⚠️  {date}: 无数据")

if __name__ == "__main__":
    read_factor_values()