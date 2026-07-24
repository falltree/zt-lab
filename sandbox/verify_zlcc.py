#!/usr/bin/env python3
"""
使用真实数据验证ZLCC主力筹码因子 - 一个上海股，一个深圳股
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime
from engines.factors.validated.zlcc.zlcc import compute_zlcc
from core.path_guard import PathGuard

print("=" * 140)
print(" " * 40 + "ZLCC 主力筹码因子验证")
print("=" * 140)
print()

# 读取真实数据 - 2020年10月-2021年1月 和 2023年10月-2024年1月
print("[1/4] 读取真实日线数据...")
data_files = []

# 2020-2021年数据
for year in [2020]:
    for month in [10, 11, 12]:
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
data_files.append(PathGuard.get_raw_path("daily", year=2021, month=1))

# 2023-2024年数据
for year in [2023]:
    for month in [10, 11, 12]:
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
data_files.append(PathGuard.get_raw_path("daily", year=2024, month=1))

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

# 选择股票
print("[2/4] 选择股票...")
# 上海股：600000（浦发银行），深圳股：000001（平安银行）
selected_symbols = ['600000', '000001']
print(f"✓ 选中的股票:")
print(f"   - 上海股: 600000 (浦发银行)")
print(f"   - 深圳股: 000001 (平安银行)")

# 筛选这两个股票
df = df.filter(pl.col('symbol').is_in(selected_symbols))
print(f"✓ 筛选后行数: {len(df)}")
print()

# 计算ZLCC因子
print("[3/4] 计算ZLCC因子...")
result = compute_zlcc(df)
print("✓ ZLCC因子计算完成")
print()

# 找到2021年1月和2024年1月的第一个交易日
print("[4/4] 准备显示结果...")
print()

def find_first_trading_day(df, symbol, year):
    symbol_data = df.filter(pl.col('symbol') == symbol)
    jan_dates = symbol_data.filter(
        (pl.col('date').dt.year() == year) & 
        (pl.col('date').dt.month() == 1)
    ).sort('date')
    if len(jan_dates) > 0:
        return jan_dates['date'][0]
    return None

print("=" * 140)
header = "市场        股票代码     日期                 ZL1            ZL2            ZL3            ZL6            ZL12"
print(header)
print("-" * 140)

for symbol in selected_symbols:
    market = "上海"
    if symbol.startswith('0') or symbol.startswith('3'):
        market = "深圳"
    elif symbol.startswith('6'):
        market = "上海"
    
    # 2021年1月第一个交易日
    first_day_2021 = find_first_trading_day(result, symbol, 2021)
    if first_day_2021:
        filtered_2021 = result.filter(
            (pl.col('symbol') == symbol) & 
            (pl.col('date') == first_day_2021)
        )
        if len(filtered_2021) > 0:
            row = filtered_2021.row(0, named=True)
            line = f"{market:<10} {symbol:<12} {str(first_day_2021):<15} {row['zl1']:>14.6f} {row['zl2']:>14.6f} {row['zl3']:>14.6f} {row['zl6']:>14.6f} {row['zl12']:>14.6f}"
            print(line)
    
    # 2024年1月第一个交易日
    first_day_2024 = find_first_trading_day(result, symbol, 2024)
    if first_day_2024:
        filtered_2024 = result.filter(
            (pl.col('symbol') == symbol) & 
            (pl.col('date') == first_day_2024)
        )
        if len(filtered_2024) > 0:
            row = filtered_2024.row(0, named=True)
            line = f"{market:<10} {symbol:<12} {str(first_day_2024):<15} {row['zl1']:>14.6f} {row['zl2']:>14.6f} {row['zl3']:>14.6f} {row['zl6']:>14.6f} {row['zl12']:>14.6f}"
            print(line)

print("=" * 140)
