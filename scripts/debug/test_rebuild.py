
import sys
import os
sys.path.insert(0, os.getcwd())
import time
from utils.config import load_config
from engines.factor_engine import FactorEngine
from engines.cs_engine import CSEngine

config = load_config()

print("="*80)
print("测试重建一个小范围的min60数据")
print("="*80)

# 先处理一个小范围 - 2023-10
factor_engine = FactorEngine(config)
cs_engine = CSEngine(config)

print("\nStep 1: 重建因子...")
t0 = time.time()
success = factor_engine.rebuild_factors('min60', confirm=True)
t1 = time.time()
print(f"\n因子重建完成! Success={success}, Time: {t1-t0:.1f}s")

print("\nStep 2: 重建横截面...")
t2 = time.time()
success = cs_engine.rebuild_cs_efficient('min60', confirm=True)
t3 = time.time()
print(f"\n横截面重建完成! Success={success}, Time: {t3-t2:.1f}s")

print("\n" + "="*80)
print("✅ 测试完成!")
print("="*80)
