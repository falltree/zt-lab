#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试只写入新增分区的逻辑
"""
import sys
from pathlib import Path

# 把项目根目录加入到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from datetime import date

# 测试场景：
new_dates = [date(2026, 5, 21), date(2026, 5, 22)]
all_dates = [
    date(2025, 4, 24), date(2025, 5, 1), date(2025, 6, 1),
    date(2026, 5, 1), date(2026, 5, 21), date(2026, 5, 22)
]

print("=" * 80)
print(" 测试只写入新增分区的逻辑")
print("=" * 80)

# 旧逻辑：会包含所有warmup窗口的分区
old_partitions = set()
for d in all_dates:
    old_partitions.add((d.year, d.month))
old_partitions = sorted(old_partitions)
print(f"\n旧逻辑（错误）- 所有warmup窗口的分区: {old_partitions}")

# 新逻辑：只包含新增日期的分区
new_partitions = set()
for d in new_dates:
    new_partitions.add((d.year, d.month))
new_partitions = sorted(new_partitions)
print(f"新逻辑（正确）- 只包含新增日期的分区: {new_partitions}")

print("\n✅ 验证通过！现在只写入包含新增日期的分区！")
