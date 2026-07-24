#!/usr/bin/env python3
"""
完整验证ZLCC - 加载2020年数据
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime
from engines.factors.validated.zlcc.zlcc import compute_zlcc
from core.path_guard import PathGuard

print("=" * 160)
print(" " * 70 + "ZLCC 完整验证（2020年数据）")
print("=" * 160)
print()

# 读取数据：2020年-2025年
print("[1/4] 读取完整日线数据...")
data_files = []

# 2020年
for year in [2020]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2021年
for year in [2021]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2022年
for year in [2022]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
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
print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
print()

# 选择股票
print("[2/4] 筛选股票...")
selected_symbols = ['000002', '000063']
df = df.filter(pl.col('symbol').is_in(selected_symbols))
print(f"筛选后行数: {len(df)}")
print()

# 检查000002的历史长度
for symbol in selected_symbols:
    symbol_data = df.filter(pl.col('symbol') == symbol)
    print(f"{symbol} 数据行数: {len(symbol_data)}")
    print(f"{symbol} 日期范围: {symbol_data['date'].min()} 到 {symbol_data['date'].max()}")
print()

# 计算ZLCC
print("[3/4] 计算ZLCC...")
result = compute_zlcc(df)
print("计算完成")
print()

# 显示结果
print("[4/4] 显示结果...")
print()
print("=" * 160)
header = "市场        股票代码     日期              zl1                  zl2                  zl3                  zl6                  zl12"
print(header)
print("-" * 160)

for symbol in selected_symbols:
    market = "深圳"
    
    # 2022年1月第一个交易日
    symbol_data = result.filter(pl.col('symbol') == symbol)
    date_2022 = symbol_data.filter((pl.col('date').dt.year() == 2022) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2022) > 0:
        t_date = date_2022['date'][0]
        row = date_2022.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['zl1']:<20.6f} {r['zl2']:<20.6f} {r['zl3']:<20.6f} {r['zl6']:<20.6f} {r['zl12']:<20.6f}")
    
    # 2025年1月第一个交易日
    date_2025 = symbol_data.filter((pl.col('date').dt.year() == 2025) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2025) > 0:
        t_date = date_2025['date'][0]
        row = date_2025.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['zl1']:<20.6f} {r['zl2']:<20.6f} {r['zl3']:<20.6f} {r['zl6']:<20.6f} {r['zl12']:<20.6f}")

print("=" * 160)
print()
print("用户期望值:")
print("  000002 20220104 zl12 -873138.56")
print("  000063 20220104 zl12 -177932")
