#!/usr/bin/env python3
"""
检查数据中的符号
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
from core.path_guard import PathGuard

# 读取2022年1月的数据
df = pl.read_parquet(PathGuard.get_raw_path("daily", year=2022, month=1))
print(f"总行数: {len(df)}")
print(f"列: {df.columns}")

# 查看前20个唯一符号
print("\n前20个符号:")
symbols = df.select("symbol").unique().to_series().sort()
for i, sym in enumerate(symbols[:20]):
    print(f"  {i+1}. {sym}")

print(f"\n总符号数: {len(symbols)}")
