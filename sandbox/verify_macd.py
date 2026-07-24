#!/usr/bin/env python3
"""
验证MACD因子 - 全新股票
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime
from engines.factors.validated.macd.macd import compute_macd
from core.path_guard import PathGuard

print("=" * 160)
print(" " * 70 + "MACD 因子验证（全新股票）")
print("=" * 160)
print()

# 读取数据
print("[1/4] 读取日线数据...")
data_files = []

# 2023年
for year in [2023]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2024年
for year in [2024]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2025年
for year in [2025]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))

dfs = []
for file in data_files:
    if os.path.exists(file):
        dfs.append(pl.read_parquet(file))

df = pl.concat(dfs)
df = df.sort(["symbol", "date"])
print(f"总数据行数: {len(df)}")
print()

# 选择全新股票（从未验证过的）
# 已验证过的股票：000001,000002,000004,000005,000007,000063,600000,600001,600004
print("[2/4] 选择全新股票...")
selected_symbols = ['000008', '600006']
print(f"选中全新股票: {selected_symbols}")
print("  - 000008 (深圳): 神州高铁")
print("  - 600006 (上海): 东风汽车")
print()

# 筛选
df = df.filter(pl.col('symbol').is_in(selected_symbols))
print(f"筛选后行数: {len(df)}")
print()

# 检查数据长度
for symbol in selected_symbols:
    symbol_data = df.filter(pl.col('symbol') == symbol)
    print(f"{symbol} 数据行数: {len(symbol_data)}")
    if len(symbol_data) > 0:
        print(f"{symbol} 日期范围: {symbol_data['date'].min()} 到 {symbol_data['date'].max()}")
print()

# 计算MACD
print("[3/4] 计算MACD...")
result = compute_macd(df)
print("计算完成")
print()

# 显示结果
print("[4/4] 显示结果...")
print()
print("=" * 160)
header = "市场        股票代码     日期              dif                  dea                  macd"
print(header)
print("-" * 160)

for symbol in selected_symbols:
    market = "深圳"
    if symbol.startswith('6'):
        market = "上海"
    
    # 2024年1月第一个交易日
    symbol_data = result.filter(pl.col('symbol') == symbol)
    date_2024 = symbol_data.filter((pl.col('date').dt.year() == 2024) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2024) > 0:
        t_date = date_2024['date'][0]
        row = date_2024.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['dif']:<20.6f} {r['dea']:<20.6f} {r['macd']:<20.6f}")
    
    # 2025年1月第一个交易日
    date_2025 = symbol_data.filter((pl.col('date').dt.year() == 2025) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2025) > 0:
        t_date = date_2025['date'][0]
        row = date_2025.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['dif']:<20.6f} {r['dea']:<20.6f} {r['macd']:<20.6f}")

print("=" * 160)
