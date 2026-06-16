
import sys
import os
sys.path.insert(0, os.getcwd())

import pandas as pd
import numpy as np
import time
from pathlib import Path
import polars as pl

from utils.config import load_config
from engines.symbol_map_manager import SymbolMapManager
from engines.factors_46 import compute_all_factors

def main():
    config = load_config()
    symbol_manager = SymbolMapManager(config)
    
    print("="*80)
    print("🚀 测试 min60 因子计算")
    print("="*80)
    
    # Step 1: 加载测试用的min60数据（先试一个月）
    print("\n📊 Step 1: 加载测试数据...")
    test_months = [
        ('2022', '01'),
    ]
    
    raw_path = Path(config['storage']['raw_path']) / 'min60'
    
    dfs = []
    for year, month in test_months:
        file_path = raw_path / f"year={year}" / f"month={month}" / "data.parquet"
        if file_path.exists():
            df = pl.read_parquet(file_path)
            print(f"  ✓ 加载 {year}-{month}: {len(df):,} 条")
            dfs.append(df)
    
    if not dfs:
        print("❌ 没有找到数据！")
        return
    
    test_df = pl.concat(dfs, rechunk=True)
    
    # 预处理：替换stock_code为symbol_index
    print("\n📊 Step 2: 预处理数据...")
    stock_codes = test_df['stock_code'].to_list()
    print(f"  总记录数: {len(test_df):,}")
    print(f"  股票数: {len(set(stock_codes))}")
    
    # 添加symbol_index列
    symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
    test_df = test_df.with_columns(
        pl.Series("symbol_index", symbol_indices).cast(pl.Int32)
    )
    
    # 按(symbol_index, date)排序（这是compute_all_factors需要的！）
    test_df = test_df.sort(['symbol_index', 'date'])
    
    # 检查数据列
    print(f"\n📊 Step 3: 数据列检查...")
    print(f"  列名: {test_df.columns}")
    
    required_cols = ['datetime', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'stock_code', 'symbol_index']
    for col in required_cols:
        if col not in test_df.columns:
            print(f"  ❌ 缺少必需列: {col}")
            return
    
    print(f"  ✓ 所有必需列都存在！")
    
    # Step 4: 计算因子
    print("\n🚀 Step 4: 开始计算因子...")
    start_time = time.time()
    
    factor_df = compute_all_factors(test_df, 'min60')
    
    compute_time = time.time() - start_time
    print(f"✓ 因子计算完成！耗时: {compute_time:.2f} 秒")
    print(f"✓ 因子记录数: {len(factor_df):,}")
    
    # 检查生成的因子
    print(f"\n📊 Step 5: 因子质量检查...")
    factor_cols = [col for col in factor_df.columns 
                  if col not in ['date', 'symbol_index', '__index_level_0__',
                                 'open', 'high', 'low', 'close', 'volume', 'amount',
                                 'stock_code', 'datetime']
                  and not col.endswith('_rank') and not col.endswith('_std')]
    
    print(f"✓ 计算的因子数: {len(factor_cols)}")
    print(f"✓ 因子名称: {factor_cols}")
    
    # 检查数据统计
    print(f"\n📊 Step 6: 因子统计...")
    
    # 选几个样本检查
    sample_factor = factor_cols[0] if len(factor_cols) > 0 else None
    if sample_factor:
        factor_vals = factor_df[sample_factor].to_pandas()
        print(f"\n{sample_factor} 统计:")
        print(f"  最小值: {factor_vals.min():.4f}")
        print(f"  最大值: {factor_vals.max():.4f}")
        print(f"  平均值: {factor_vals.mean():.4f}")
        print(f"  标准差: {factor_vals.std():.4f}")
        print(f"  空值数: {factor_vals.isna().sum()}")
    
    # 检查时间跨度
    print(f"\n📊 Step 7: 时间跨度验证...")
    dates = sorted(factor_df['date'].unique())
    print(f"  日期范围: {dates[0]} ~ {dates[-1]}")
    print(f"  交易日数: {len(dates)}")
    
    # 检查数据完整性
    print(f"\n✅ Step 8: 验证完成！")
    print("\n" + "="*80)
    print("🎉 测试成功！")
    print("="*80)
    print(f"- 测试月份: {', '.join([f'{y}-{m}' for y,m in test_months])}")
    print(f"- 处理记录: {len(test_df):,}")
    print(f"- 因子记录: {len(factor_df):,}")
    print(f"- 计算耗时: {compute_time:.2f} 秒")
    print(f"- 计算因子: {len(factor_cols)} 个")
    print("\n📊 前3行因子数据样例:")
    sample_df = factor_df.head(3).to_pandas()
    display_cols = [col for col in factor_df.columns if not col.endswith('_rank') and not col.endswith('_std')][:10]
    print(sample_df[display_cols])
    
    return factor_df

if __name__ == '__main__':
    factor_df = main()
