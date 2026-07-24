#!/usr/bin/env python3
"""检查 raw data 的列"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.path_guard import PathGuard
import polars as pl
from datetime import datetime


# 检查现有的 2026-04 的数据
raw_path = PathGuard.get_raw_path('daily', 2026, 4)
if raw_path.exists():
    data_path = raw_path / "data.parquet"
    if data_path.exists():
        df = pl.read_parquet(data_path)
        print("现有数据的列:")
        print(df.columns)
        print("")
        print("头3行:")
        print(df.head(3))

print("\n" + "="*80)

# 同时检查新的 data 是什么列结构
print("看看新数据（检查增量加载代码里的列）")
