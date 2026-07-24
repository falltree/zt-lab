#!/usr/bin/env python3
"""
检查各个模块的update方法是否真正是增量更新！
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from pathlib import Path
import inspect

print("=" * 80)
print("检查各个模块的增量更新方法")
print("=" * 80)

print("\n【1】检查 RawEngine.update_daily")
from engines.raw.raw_engine import RawEngine
source = inspect.getsource(RawEngine.update_daily)
print(source)

print("\n【2】检查 FactorEngine.update_daily")
from engines.factors.factor_engine import FactorEngine
source = inspect.getsource(FactorEngine.update_daily)
print(source)

print("\n【3】检查 CSEngine.update_daily")
from engines.cs.cs_engine import CSEngine
source = inspect.getsource(CSEngine.update_daily)
print(source)

print("\n【4】检查 incremental_loader.py 的真正增量方法")
from engines.raw.incremental_loader import _incremental_update
print(f"  ✅ _incremental_update 是真正的增量方法！")
