#!/usr/bin/env python3
"""
使用真实数据验证DMI因子 - 对比新旧实现
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime, timedelta
from engines.factors.validated.dmi.dmi import compute_dmi
from engines.factors.legacy.factors_46 import _dmi_tdx
from core.path_guard import PathGuard

print("=" * 100)
print(" " * 30 + "DMI 因子验证 - 使用真实数据 & 对比新旧实现")
print("=" * 100)
print()

# 读取真实数据
print("[1/4] 读取真实数据...")
# 读取2021年10月-12月和2022年1月的数据以获取足够的历史
data_files = [
    PathGuard.get_raw_path("daily", year=2021, month=10),
    PathGuard.get_raw_path("daily", year=2021, month=11),
    PathGuard.get_raw_path("daily", year=2021, month=12),
    PathGuard.get_raw_path("daily", year=2022, month=1),
]

dfs = []
for file in data_files:
    if os.path.exists(file):
        dfs.append(pl.read_parquet(file))
        print(f"✓ 读取: {file}")
    else:
        print(f"✗ 文件不存在: {file}")

if not dfs:
    print("错误: 没有找到有效的数据文件！")
    sys.exit(1)

df = pl.concat(dfs)
# 按 symbol 和 date 排序！
df = df.sort(["symbol", "date"])
print(f"✓ 总数据行数: {len(df)}")
print()

# 筛选两只股票
print("[2/4] 筛选股票数据...")
symbols = ['000001', '000002']
df = df.filter(pl.col('symbol').is_in(symbols))
print(f"✓ 筛选后行数: {len(df)}")
print(f"✓ 股票: {symbols}")
print()

# 计算新的DMI因子
print("[3/4] 计算新DMI因子...")
result_new = compute_dmi(df)
print("✓ 新DMI因子计算完成")
print()

# 计算旧的DMI因子（对比用）
print("[4/4] 计算旧DMI因子（对比用）...")
# 初始化结果数组
pdi_old_arr = np.zeros(len(df))
pdi_old_arr[:] = np.nan
mdi_old_arr = np.zeros(len(df))
mdi_old_arr[:] = np.nan
adx_old_arr = np.zeros(len(df))
adx_old_arr[:] = np.nan

# 按symbol分组计算旧的实现
for symbol in symbols:
    symbol_mask = df['symbol'] == symbol
    symbol_df = df.filter(symbol_mask)
    
    high_arr = symbol_df['high'].to_numpy()
    low_arr = symbol_df['low'].to_numpy()
    close_arr = symbol_df['close'].to_numpy()
    
    pdi_old, mdi_old, adx_old = _dmi_tdx(high_arr, low_arr, close_arr, 14, 6)
    
    symbol_indices = np.where(symbol_mask.to_numpy())[0]
    pdi_old_arr[symbol_indices] = pdi_old
    mdi_old_arr[symbol_indices] = mdi_old
    adx_old_arr[symbol_indices] = adx_old

print("✓ 旧DMI因子计算完成")
print()

# 显示结果对比
target_date = datetime(2022, 1, 4)
print("=" * 130)
print(f"{'股票':<10} {'日期':<12} {'PDI(新)':>10} {'PDI(旧)':>10} {'MDI(新)':>10} {'MDI(旧)':>10} {'ADX(新)':>10} {'ADX(旧)':>10}")
print("-" * 130)

for symbol in symbols:
    filtered = result_new.filter(
        (pl.col('symbol') == symbol) & 
        (pl.col('date') == target_date)
    )
    
    if len(filtered) > 0:
        row = filtered.row(0, named=True)
        
        pdi_new = row.get('pdi', np.nan)
        mdi_new = row.get('mdi', np.nan)
        adx_new = row.get('adx', np.nan)
        
        # 获取旧的结果
        idx = np.where((df['symbol'] == symbol) & (df['date'] == target_date))[0]
        if len(idx) > 0:
            pdi_old = pdi_old_arr[idx[0]]
            mdi_old = mdi_old_arr[idx[0]]
            adx_old = adx_old_arr[idx[0]]
        else:
            pdi_old = np.nan
            mdi_old = np.nan
            adx_old = np.nan
        
        date_str = target_date.strftime('%Y-%m-%d')
        print(f"{symbol:<10} {date_str:<12} {pdi_new:>10.2f} {pdi_old:>10.2f} {mdi_new:>10.2f} {mdi_old:>10.2f} {adx_new:>10.2f} {adx_old:>10.2f}")

print("=" * 130)
print()
print("用户预期值 (000001, 2022-01-04):")
print(f"  PDI: 3.80, MDI: 39.49, ADX: 58.55")
print()
