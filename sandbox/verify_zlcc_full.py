#!/usr/bin/env python3
"""
使用真实完整数据验证ZLCC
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
print(" " * 70 + "ZLCC 完整验证")
print("=" * 160)
print()

# 读取更多数据：2020年-2024年
print("[1/4] 读取更多日线数据...")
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
data_files.append(PathGuard.get_raw_path("daily", year=2024, month=1))

dfs = []
for file in data_files:
    if os.path.exists(file):
        dfs.append(pl.read_parquet(file))
    else:
        print(f"  跳过: {file}")

df = pl.concat(dfs)
df = df.sort(["symbol", "date"])
print(f"总数据行数: {len(df)}")
print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
print()

# 选600000
print("[2/4] 筛选600000...")
df = df.filter(pl.col('symbol') == '600000')
print(f"600000 行数: {len(df)}")
print(f"600000 日期: {df['date'].min()} 到 {df['date'].max()}")
print()

# 计算ZLCC
print("[3/4] 计算ZLCC...")
result = compute_zlcc(df)
print("计算完成")
print()

# 找目标日期
target_date1 = datetime(2021, 1, 4)
target_date2 = datetime(2024, 1, 2)

print("[4/4] 显示结果...")
print()
print("=" * 160)
print(f"{'股票':<10} {'日期':<15} {'zl1':<20} {'zl2':<20} {'zl3':<20} {'zl6':<20} {'zl12':<20}")
print("-" * 160)

for target_date in [target_date1, target_date2]:
    row = result.filter(pl.col('date') == target_date)
    if len(row) > 0:
        r = row.row(0, named=True)
        print(f"{r['symbol']:<10} {str(target_date.date()):<15} {r['zl1']:<20.6f} {r['zl2']:<20.6f} {r['zl3']:<20.6f} {r['zl6']:<20.6f} {r['zl12']:<20.6f}")

print("=" * 160)
print()
print("用户期望值:")
print("  20240102: zl1 -12232.33, zl2 -22521.23, zl3 -53782.39, zl6 -79834.37, zl12 -142902.69")
print("  20210104: zl1 -462.25, zl2 519.11, zl3 -104119.16, zl6 -388917.09, zl12 -474162.56")
