#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试：检查原始通达信数据和现有raw数据的最新日期
"""
import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
from engines.raw_engine import RawEngine
import random
import logging

# 设置日志级别为DEBUG
logging.basicConfig(level=logging.DEBUG)

print("="*80)
print("🔍 检查原始通达信数据和现有raw数据的最新日期")
print("="*80)

config = load_config()
engine = RawEngine(config)

# ============ 第一部分：先快速扫描原始通达信数据找最新日期 ============
tdx_files = engine._find_tdx_files('daily')
print(f"找到 {len(tdx_files)} 个通达信文件")

print("\n快速扫描前100个随机文件，查找最新日期...")
latest_tdx_date = None

# 扫描前100个文件（随机打乱顺序，找最新日期）
scan_files = tdx_files.copy()
random.shuffle(scan_files)
scan_count = 0
max_scan = 100

for file_path in scan_files:
    scan_count += 1
    if scan_count > max_scan:
        break
    filename = os.path.basename(file_path)
    if filename.endswith('.txt'):
        try:
            df = engine.parse_txt_file(file_path)
            if df is not None and len(df) > 0:
                file_latest = df['date'].max()
                if latest_tdx_date is None or file_latest > latest_tdx_date:
                    latest_tdx_date = file_latest
        except Exception as e:
            continue

if latest_tdx_date:
    print(f"\n✅ 原始通达信数据最新日期: {latest_tdx_date}")
else:
    print("\n❌ 没有找到日期")
    sys.exit(1)

# ============ 第二部分：检查已处理的raw数据的最新日期 ============
latest_existing_date = None
if engine._has_converted_data('daily'):
    print("\n检查已处理的raw数据最新日期...")
    existing = engine._load_from_parquet('daily')
    all_dates = []
    for df in existing.values():
        if 'date' in df.columns:
            all_dates.extend(df['date'].tolist())
    if all_dates:
        latest_existing_date = max(all_dates)
        print(f"✅ 现有 raw 数据最新日期: {latest_existing_date}")
else:
    print("\n没有已处理的raw数据")

# ============ 第三部分：检查是否需要更新 ============
print("\n" + "="*80)
if latest_existing_date is not None and latest_existing_date >= latest_tdx_date:
    print("✅ 没有新增的通达信数据，无需更新！")
else:
    print("⚠️ 检测到新的通达信数据，需要更新！")
    
    if latest_existing_date:
        print(f"  - 现有数据最新日期: {latest_existing_date}")
    print(f"  - 原始数据最新日期: {latest_tdx_date}")

print("="*80)
