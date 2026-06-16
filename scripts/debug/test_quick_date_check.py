#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试快速获取最新日期
"""
import sys
import os
import time
sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
from engines.raw_engine import RawEngine

print("="*80)
print("测试快速获取最新日期")
print("="*80)

config = load_config()
engine = RawEngine(config)

# 测试快速方法
print("\n--- 测试快速方法 ---")
start = time.time()
latest_date = engine._get_latest_date_quick('daily')
elapsed = time.time() - start
print(f"✅ 快速方法: {latest_date}")
print(f"   耗时: {elapsed:.3f}秒")

print("\n" + "="*80)
print("✅ 快速检查完成！")
print("="*80)
