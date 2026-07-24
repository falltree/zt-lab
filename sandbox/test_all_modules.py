#!/usr/bin/env python3
"""
检查所有模块是否可以正常导入，datahub是否可以运行基本命令
"""
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

print("=" * 80)
print("检查模块导入")
print("=" * 80)

print("\n1. 检查 core 模块...")
try:
    from core.state_manager import StateManager
    print("   ✓ core.state_manager")
except Exception as e:
    print(f"   ✗ core.state_manager: {e}")
    import traceback
    traceback.print_exc()

try:
    from core.path_guard import PathGuard
    print("   ✓ core.path_guard")
except Exception as e:
    print(f"   ✗ core.path_guard: {e}")

try:
    from core.logger import Logger
    print("   ✓ core.logger")
except Exception as e:
    print(f"   ✗ core.logger: {e}")

print("\n2. 检查 engines 模块...")
try:
    from engines.raw.raw_engine import RawEngine
    print("   ✓ engines.raw.raw_engine")
except Exception as e:
    print(f"   ✗ engines.raw.raw_engine: {e}")
    import traceback
    traceback.print_exc()

try:
    from engines.factors.factor_engine import FactorEngine
    print("   ✓ engines.factors.factor_engine")
except Exception as e:
    print(f"   ✗ engines.factors.factor_engine: {e}")
    import traceback
    traceback.print_exc()

try:
    from engines.cs.cs_engine import CSEngine
    print("   ✓ engines.cs.cs_engine")
except Exception as e:
    print(f"   ✗ engines.cs.cs_engine: {e}")
    import traceback
    traceback.print_exc()

print("\n3. 检查验证器模块...")
try:
    from engines.factors.factor_validator import FactorValidator
    print("   ✓ engines.factors.factor_validator")
except Exception as e:
    print(f"   ✗ engines.factors.factor_validator: {e}")

try:
    from engines.cs.cs_validator import CSValidator
    print("   ✓ engines.cs.cs_validator")
except Exception as e:
    print(f"   ✗ engines.cs.cs_validator: {e}")

try:
    from engines.raw.raw_validator import RawValidator
    print("   ✓ engines.raw.raw_validator")
except Exception as e:
    print(f"   ✗ engines.raw.raw_validator: {e}")

print("\n4. 检查 datahub 模块...")
try:
    from datahub import DataHub
    print("   ✓ datahub")
except Exception as e:
    print(f"   ✗ datahub: {e}")
    import traceback
    traceback.print_exc()

print("\n5. 检查状态...")
try:
    StateManager.load()
    print(f"   ✓ StateManager 已加载")
    print(f"     raw_daily:    {StateManager.get_last_update('raw_daily')}")
    print(f"     factor_daily: {StateManager.get_last_update('factor_daily')}")
    print(f"     cs_daily:     {StateManager.get_last_update('cs_daily')}")
    print(f"     datahub:      {StateManager.get_last_update('datahub')}")
except Exception as e:
    print(f"   ✗ StateManager: {e}")

print("\n" + "=" * 80)
print("检查完成")
print("=" * 80)
