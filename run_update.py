#!/usr/bin/env python3
"""运行全量增量更新"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
from utils.config import load_config
from datahub import DataHub

config = load_config()
dh = DataHub(config)

print("="*80)
print("执行全量增量更新: dh.update('all', 'daily', confirm=True)")
print("="*80)

result = dh.update('all', 'daily', confirm=True)

print("\n" + "="*80)
if result:
    print("✅ 增量更新完成！")
else:
    print("❌ 增量更新可能失败！")
print("="*80)
