#!/usr/bin/env python3
"""
验证RSI因子
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime
from engines.factors.validated.rsi.rsi import compute_rsi
from core.path_guard import PathGuard

print("=" * 140)
print(" " * 60 + "RSI 因子验证")
print("=" * 140)
print()

# 读取数据：2022-2023年和2025-2026年
print("[1/4] 读取日线数据...")
data_files = []

# 2022年
for year in [2022]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2023年
for year in [2023]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2025年
for year in [2025]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2026年
data_files.append(PathGuard.get_raw_path("daily", year=2026, month=1))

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
print("[2/4] 选择股票...")
selected_symbols = ['600000', '000001']
print(f"选中股票: {selected_symbols}")

# 筛选
df = df.filter(pl.col('symbol').is_in(selected_symbols))
print(f"筛选后行数: {len(df)}")
print()

# 检查数据长度
for symbol in selected_symbols:
    symbol_data = df.filter(pl.col('symbol') == symbol)
    print(f"{symbol} 数据行数: {len(symbol_data)}")
    print(f"{symbol} 日期范围: {symbol_data['date'].min()} 到 {symbol_data['date'].max()}")
print()

# 计算RSI
print("[3/4] 计算RSI...")
result = compute_rsi(df)
print("计算完成")
print()

# 显示结果
print("[4/4] 显示结果...")
print()
print("=" * 140)
header = "市场        股票代码     日期              rsi1                 rsi2                 rsi3"
print(header)
print("-" * 140)

for symbol in selected_symbols:
    market = "深圳"
    if symbol.startswith('6'):
        market = "上海"
    
    # 2023年1月第一个交易日
    symbol_data = result.filter(pl.col('symbol') == symbol)
    date_2023 = symbol_data.filter((pl.col('date').dt.year() == 2023) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2023) > 0:
        t_date = date_2023['date'][0]
        row = date_2023.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['rsi1']:<20.6f} {r['rsi2']:<20.6f} {r['rsi3']:<20.6f}")
    
    # 2026年1月第一个交易日
    date_2026 = symbol_data.filter((pl.col('date').dt.year() == 2026) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2026) > 0:
        t_date = date_2026['date'][0]
        row = date_2026.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['rsi1']:<20.6f} {r['rsi2']:<20.6f} {r['rsi3']:<20.6f}")

print("=" * 140)
