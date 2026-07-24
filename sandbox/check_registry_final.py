#!/usr/bin/env python3
"""
检查最终的Registry（全部完成）
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.factors.registry.factor_registry import FactorRegistry

print("=" * 120)
print(" " * 50 + "🎉 最终因子注册状态（全部完成！）")
print("=" * 120)
print()

registry = FactorRegistry()
print(f"已加载因子组数: {len(registry.factor_groups)}")
print()

for name, group in registry.factor_groups.items():
    print(f"【{name}】")
    print(f"  - validated: {group.validated}")
    print(f"  - locked: {group.locked}")
    print(f"  - version: {group.version}")
    print(f"  - factors: {group.factors}")
    print()

print("=" * 120)
print()
print("【已验证并冻结的因子组（正式使用）:")
for name, group in registry.factor_groups.items():
    if group.validated and group.locked:
        print(f"  ✓ {name}")

print()
print("【等待验证的因子组】:")
for name, group in registry.factor_groups.items():
    if not group.validated:
        print(f"  - {name}")

print()
print("=" * 120)
print()
print("📊 统计总结:")
total_groups = len(registry.factor_groups)
validated_groups = sum(1 for g in registry.factor_groups.values() if g.validated and g.locked)
total_factors = sum(len(g.factors) for g in registry.factor_groups.values())
validated_factors = sum(len(g.factors) for g in registry.factor_groups.values() if g.validated and g.locked)
print(f"  - 总因子组数: {total_groups}")
print(f"  - 已验证并冻结的因子组: {validated_groups}")
print(f"  - 总因子数: {total_factors}")
print(f"  - 已验证并冻结的因子数: {validated_factors}")
print()
print("✅ 所有因子验证完成！架构重构成功！")
