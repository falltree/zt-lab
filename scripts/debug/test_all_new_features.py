#!/usr/bin/env python3
"""测试所有新增功能：repair 和 update"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
from utils.config import load_config
from datahub import DataHub

config = load_config()
dh = DataHub(config)

print("="*80)
print("测试所有新功能: repair 和 update")
print("="*80)

print("\n" + "="*80)
print("1. 测试 repair（仅预览，不执行）")
print("="*80)

# 测试单个月份修复
print("\n测试修复单个月份 (202504):")
result = dh.repair('factor', '202504', 'daily', confirm=False)
print(f"  结果: {result}")

# 测试多个日期修复
print("\n测试修复多个日期 (2025-04-01,2025-04-02):")
result = dh.repair('cs', '2025-04-01,2025-04-02', 'daily', confirm=False)
print(f"  结果: {result}")

print("\n" + "="*80)
print("2. 测试 update（仅预览，不执行）")
print("="*80)

print("\n测试增量更新:")
result = dh.update('all', 'daily', confirm=False)
print(f"  结果: {result}")

print("\n" + "="*80)
print("3. 使用说明")
print("="*80)

print("""
完整的使用方法:

1. repair（指定日期/区间修复）:
   - dh.repair('raw', '202504', 'daily', confirm=True)          # 修复2025年4月
   - dh.repair('factor', '202504-202506', 'daily', confirm=True) # 修复2025年4-6月
   - dh.repair('cs', '2025-04-01', 'daily', confirm=True)         # 修复2025年4月1日
   - dh.repair('all', '2025', 'daily', confirm=True)              # 修复2025年全年
   - dh.repair('raw', '2025-04-01,2025-04-02', 'daily', confirm=True) # 修复多个日期
   - dh.repair('factor', None, 'daily', confirm=True)              # 不指定日期，退化为全量rebuild

2. update（增量更新）:
   - dh.update('all', 'daily', confirm=True) # 更新所有层（只处理新增的通达信数据）
   - dh.update('raw', 'daily', confirm=True) # 只更新raw
   - dh.update('factor', 'daily', confirm=True) # 只更新factor
   - dh.update('cs', 'daily', confirm=True) # 只更新cs
""")

print("="*80)
print("✅ 所有新功能测试完成！")
print("="*80)
