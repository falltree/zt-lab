#!/usr/bin/env python3
"""
对比新旧ZLCC计算
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime
from engines.factors.validated.zlcc.zlcc import compute_zlcc
from engines.factors.legacy.factors_46 import compute_zlcc as compute_zlcc_old
from core.path_guard import PathGuard

print("=" * 140)
print(" " * 60 + "ZLCC 新旧代码对比")
print("=" * 140)
print()

# 读取数据
data_files = []
for year in [2020]:
    for month in [10, 11, 12]:
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
data_files.append(PathGuard.get_raw_path("daily", year=2021, month=1))

dfs = []
for file in data_files:
    if os.path.exists(file):
        dfs.append(pl.read_parquet(file))

df = pl.concat(dfs)
df = df.sort(["symbol", "date"])

# 选600000
df = df.filter(pl.col('symbol') == '600000')
print(f"600000 数据行数: {len(df)}")
print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
print()

# 新代码计算
result_new = compute_zlcc(df)
# 旧代码计算
result_old = compute_zlcc_old(df)

# 对齐
target_date = datetime(2021, 1, 4)
print(f"目标日期: {target_date}")
print()

row_new = result_new.filter(pl.col('date') == target_date)
if len(row_new) > 0:
    rnew = row_new.row(0, named=True)
    print(f"新代码: zl1={rnew['zl1']:.6f}, zl2={rnew['zl2']:.6f}, zl3={rnew['zl3']:.6f}")

# 看一下旧代码返回的列
print(f"旧代码列: {result_old.columns}")
row_old = result_old.filter(pl.col('date') == target_date)
if len(row_old) > 0:
    rold = row_old.row(0, named=True)
    print(f"旧代码: zl1={rold['zl1']:.6f}, zl2={rold['zl2']:.6f}, zl3={rold['zl3']:.6f}")
