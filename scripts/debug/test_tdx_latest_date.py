#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试：扫描原始通达信数据的最新日期
"""
import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
from engines.raw_engine import RawEngine
import random

print("="*80)
print("🔍 扫描原始通达信数据的最新日期")
print("="*80)

config = load_config()
engine = RawEngine(config)

# 找通达信文件
tdx_files = engine._find_tdx_files('daily')
print(f"找到 {len(tdx_files)} 个通达信文件")

print("\n快速扫描前100个随机文件，查找最新日期...")
latest_tdx_date = None

# 随机打乱
random.shuffle(tdx_files)
scan_count = 0
max_scan = 100
files_with_data = 0

for file_path in tdx_files:
    scan_count += 1
    if scan_count > max_scan:
        break
    
    filename = os.path.basename(file_path)
    if filename.endswith('.txt'):
        try:
            df = engine.parse_txt_file(file_path)
            if df is not None and len(df) > 0:
                file_latest = df['date'].max()
                files_with_data += 1
                if latest_tdx_date is None or file_latest > latest_tdx_date:
                    latest_tdx_date = file_latest
        except Exception as e:
            continue

print(f"\n扫描了 {scan_count} 个文件，其中 {files_with_data} 个有数据")

if latest_tdx_date:
    print(f"\n✅ 原始通达信数据的最新日期: {latest_tdx_date}")
else:
    print("\n❌ 没有找到日期")

print("\n" + "="*80)
