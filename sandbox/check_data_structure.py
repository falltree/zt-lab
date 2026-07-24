#!/usr/bin/env python3
"""
检查数据结构
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard

# 检查raw daily数据
print("=" * 80)
print("检查 Raw Daily 数据")
print("=" * 80)
raw_daily_path = PathGuard.get_raw_path("daily", 2026, 5) / "data.parquet"
if raw_daily_path.exists():
    df_raw = pl.read_parquet(raw_daily_path, n_rows=5)
    print(df_raw)
    print("\n列名:", df_raw.columns)

# 检查factor daily数据
print("\n" + "=" * 80)
print("检查 Factor Daily 数据")
print("=" * 80)
factor_daily_path = PathGuard.get_factor_path("daily", 2026, 5) / "data.parquet"
if factor_daily_path.exists():
    df_factor = pl.read_parquet(factor_daily_path, n_rows=5)
    print(df_factor)
    print("\n列名:", df_factor.columns)

# 检查cs daily数据
print("\n" + "=" * 80)
print("检查 CS Daily 数据")
print("=" * 80)
cs_daily_path = PathGuard.get_cs_path("daily", 2026, 5) / "data.parquet"
if cs_daily_path.exists():
    df_cs = pl.read_parquet(cs_daily_path, n_rows=5)
    print(df_cs)
    print("\n列名:", df_cs.columns)

# 检查raw min60数据
print("\n" + "=" * 80)
print("检查 Raw Min60 数据")
print("=" * 80)
raw_min60_path = PathGuard.get_raw_path("min60", 2026, 5) / "data.parquet"
if raw_min60_path.exists():
    df_raw_min60 = pl.read_parquet(raw_min60_path, n_rows=10)
    print(df_raw_min60)
    print("\n列名:", df_raw_min60.columns)
