
"""重建min60因子和横截面数据"""
import sys
import os
sys.path.insert(0, os.getcwd())
import time
from utils.config import load_config
from datahub import DataHub

print("="*80)
print("重建min60因子和横截面数据")
print("="*80)

# Step 1: 加载配置和初始化
config = load_config()
dh = DataHub(config)

# Step 2: 重建因子
print("\n" + "="*80)
print("Step 1: 重建min60因子数据")
print("="*80)
start = time.time()
result = dh.rebuild('factors', 'min60', confirm=True)
elapsed = time.time() - start
print(f"✓ 因子重建完成，耗时: {elapsed:.1f}秒 ({elapsed/60:.1f}分钟)")

# Step 3: 重建横截面
print("\n" + "="*80)
print("Step 2: 重建min60横截面数据")
print("="*80)
start = time.time()
result = dh.rebuild('cs', 'min60', confirm=True)
elapsed = time.time() - start
print(f"✓ 横截面重建完成，耗时: {elapsed:.1f}秒 ({elapsed/60:.1f}分钟)")

print("\n" + "="*80)
print("✅ 全部重建完成！")
print("="*80)
