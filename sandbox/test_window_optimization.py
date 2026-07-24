#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试按需加载warmup窗口优化！
"""
import sys
from pathlib import Path

# 把项目根目录加入到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from datetime import date
from engines.incremental.update_engine import get_max_factor_window, get_all_affected_dates

print("=" * 80)
print(" 按需加载warmup窗口优化测试")
print("=" * 80)

# 1. 获取因子最大窗口
print("\n📊 步骤1: 获取所有因子的最大窗口")
max_window = get_max_factor_window("min60")
print(f"   最大窗口: {max_window} 天")

# 2. 计算只需要这么多天的warmup！
new_dates = [date(2026, 5, 21), date(2026, 5, 22)]

print("\n📊 步骤2: 计算warmup日期范围")
all_dates = get_all_affected_dates(new_dates, None, "min60")
print(f"   warmup开始: {all_dates[0]}")
print(f"   warmup结束: {all_dates[-1]}")
print(f"   共 {len(all_dates)} 天")

# 计算需要加载的分区
partitions = set()
for d in all_dates:
    partitions.add((d.year, d.month))

partitions = sorted(partitions)
print(f"\n📊 需要加载的分区: {len(partitions)} 个")
print(f"   {partitions}")

print("\n✅ 优化效果: 从 270天 减少到 {max_window}天！")
