#!/usr/bin/env python3
"""
检查DMI是否已注册并冻结
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.factors.registry.factor_registry import FactorRegistry

print("=" * 100)
print(" " * 35 + "检查因子 Registry 状态")
print("=" * 100)
print()

registry = FactorRegistry()
print(f"✓ 已加载的因子组数: {len(registry.factor_groups)}")
print()

# 查看所有因子组的状态
for name, group in registry.factor_groups.items():
    print(f"{name} 组:")
    print(f"  - validated: {group.validated}")
    print(f"  - locked: {group.locked}")
    print(f"  - version: {group.version}")
    print(f"  - factors: {group.factors}")
    print()

print("=" * 100)
print()
print("已验证并冻结的因子组:")
for name, group in registry.factor_groups.items():
    if group.validated and group.locked:
        print(f"✓ {name}")
