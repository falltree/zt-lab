#!/usr/bin/env python3
"""
DataHub 使用示例
展示如何通过 datahub 重建各层数据
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
from utils.config import load_config
from datahub import DataHub

# 初始化 DataHub
config = load_config()
dh = DataHub(config)

print("="*70)
print("       📚 DataHub 完整使用示例")
print("="*70)

print("""
📌 基本用法：

1️⃣ 只重建 Raw层：
   dh.rebuild('raw', 'daily', confirm=True)
   或者
   dh.repair('raw', 'daily', confirm=True)

2️⃣ 只重建 Factor层：
   dh.rebuild('factor', 'daily', confirm=True)
   (也支持 'factors')

3️⃣ 只重建 CS层：
   dh.rebuild('cs', 'daily', confirm=True)
   (也支持 'cs_engine')

4️⃣ 一次性重建所有层：
   dh.rebuild('all', 'daily', confirm=True)

📌 安全模式（先预览）：
   dh.rebuild('all', 'daily', confirm=False)

📌 加载数据：
   df_raw = dh.load_raw_data('daily')
   df_factor = dh.load_factor_data('daily')
   df_cs = dh.load_cs_data('daily')

📌 观测轨（还原股票代码）：
   df_factor_with_symbols = dh.load_factor_data('daily', restore_symbols=True)
""")

print("="*70)
print("现在运行示例 - 重建CS层（演示）：")
print("="*70)
print("注：实际生产中，请设置 confirm=True 来执行！")

# 示例：先预览重建CS层
dh.rebuild('cs', 'daily', confirm=False)

print("\n" + "="*70)
print("✅ 使用示例完成！")
print("="*70)
