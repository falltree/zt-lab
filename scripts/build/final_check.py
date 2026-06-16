#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终全量验证
"""
import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
from pathlib import Path
import polars as pl

print("="*80)
print("最终全量验证")
print("="*80)

config = load_config()
layers = [
    ("Raw", config['storage']['raw_path']), 
    ("Factors", config['storage']['factors_path']), 
    ("CS", config['storage']['cs_path'])
]

for name, path_str in layers:
    print("-"*60)
    print(f"验证 {name} 层")
    path = Path(path_str) / "daily"
    if not path.exists():
        print(f"  ❌ 路径不存在")
        continue

    year_dirs = sorted([d for d in path.glob("year=*") if d.is_dir()])
    years = [int(d.name.split("=")[1]) for d in year_dirs]
    print(f"  年份数: {len(years)}, 从 {min(years)} 到 {max(years)}")

    total_records = 0
    total_months = 0
    max_date = None

    for year_dir in year_dirs:
        for month_dir in sorted(year_dir.glob("month=*")):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                total_months += 1
                df = pl.read_parquet(data_file)
                total_records += len(df)
                if len(df) > 0:
                    current_max = df['date'].max()
                    if max_date is None or current_max > max_date:
                        max_date = current_max

    print(f"  总月数: {total_months}")
    print(f"  总记录: {total_records:,}")
    print(f"  最新日期: {max_date}")

print("="*80)
print("✅ 全量验证完成！")
print("="*80)
