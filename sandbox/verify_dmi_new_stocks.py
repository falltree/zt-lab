#!/usr/bin/env python3
"""
使用真实数据验证DMI因子 - 两个新股票
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime
from engines.factors.validated.dmi.dmi import compute_dmi
from core.path_guard import PathGuard

print("=" * 110)
print(" " * 35 + "DMI 因子验证 - 两个新股票")
print("=" * 110)
print()

# 读取真实数据 - 2022年10月-2023年1月 和 2025年10月-2026年1月
print("[1/4] 读取真实日线数据...")
data_files = []

# 2022-2023年数据
for year in [2022]:
    for month in [10, 11, 12]:
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
data_files.append(PathGuard.get_raw_path("daily", year=2023, month=1))

# 2025-2026年数据
for year in [2025]:
    for month in [10, 11, 12]:
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
data_files.append(PathGuard.get_raw_path("daily", year=2026, month=1))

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
# 按 symbol 和 date 排序
df = df.sort(["symbol", "date"])
print(f"✓ 总数据行数: {len(df)}")
print()

# 选择两个新股票 - 不是 000001 和 000002
print("[2/4] 选择两个新股票...")
all_symbols = df['symbol'].unique().to_list()
# 选 000004 和 000006
selected_symbols = ['000004', '000006']
print(f"✓ 选中的股票: {selected_symbols}")

# 筛选这两个股票
df = df.filter(pl.col('symbol').is_in(selected_symbols))
print(f"✓ 筛选后行数: {len(df)}")
print()

# 计算新DMI因子
print("[3/4] 计算DMI因子...")
result = compute_dmi(df)
print("✓ DMI因子计算完成")
print()

# 确定目标日期 - 2023年1月和2026年1月的第一个交易日
print("[4/4] 准备显示结果...")
print()

# 先看看数据中的日期范围
for symbol in selected_symbols:
    symbol_dates = df.filter(pl.col('symbol') == symbol)['date'].to_list()
    print(f"{symbol} 的日期范围: {symbol_dates[0]} 到 {symbol_dates[-1]}")
print()

# 找到2023年1月和2026年1月的第一个交易日
def find_first_trading_day(df, symbol, year):
    symbol_data = df.filter(pl.col('symbol') == symbol)
    jan_dates = symbol_data.filter(
        (pl.col('date').dt.year() == year) & 
        (pl.col('date').dt.month() == 1)
    ).sort('date')
    if len(jan_dates) > 0:
        return jan_dates['date'][0]
    return None

print("=" * 110)
print(f"{'股票':<10} {'日期':<12} {'PDI':>12} {'MDI':>12} {'ADX':>12}")
print("-" * 110)

for symbol in selected_symbols:
    # 2023年1月第一个交易日
    first_day_2023 = find_first_trading_day(result, symbol, 2023)
    if first_day_2023:
        filtered_2023 = result.filter(
            (pl.col('symbol') == symbol) & 
            (pl.col('date') == first_day_2023)
        )
        if len(filtered_2023) > 0:
            row = filtered_2023.row(0, named=True)
            print(f"{symbol:<10} {str(first_day_2023):<12} {row['pdi']:>12.4f} {row['mdi']:>12.4f} {row['adx']:>12.4f}")
    
    # 2026年1月第一个交易日
    first_day_2026 = find_first_trading_day(result, symbol, 2026)
    if first_day_2026:
        filtered_2026 = result.filter(
            (pl.col('symbol') == symbol) & 
            (pl.col('date') == first_day_2026)
        )
        if len(filtered_2026) > 0:
            row = filtered_2026.row(0, named=True)
            print(f"{symbol:<10} {str(first_day_2026):<12} {row['pdi']:>12.4f} {row['mdi']:>12.4f} {row['adx']:>12.4f}")

print("=" * 110)
