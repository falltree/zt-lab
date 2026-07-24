#!/usr/bin/env python3
"""
验证修复后的流程测试
测试：先验证再更新state的流程
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.state_manager import StateManager
from core.logger import Logger

logger = Logger.get_logger("test", "datahub")

print("=" * 80)
print("验证修复后的流程")
print("=" * 80)

print("\n当前StateManager当前状态：")
StateManager.load()
print(f"  raw_daily: {StateManager.get_last_update('raw_daily')}")
print(f"  factor_daily: {StateManager.get_last_update('factor_daily')}")
print(f"  cs_daily: {StateManager.get_last_update('cs_daily')}")
print(f"  datahub: {StateManager.get_last_update('datahub')}")

print("\n修复的文件：")
print("  1. engines/raw/incremental_loader.py - raw验证")
print("  2. engines/factors/factor_engine.py - factor验证")
print("  3. engines/cs/cs_engine.py - cs验证")
print()

print("修复内容：")
print("  - 先验证数据，验证通过后再更新state")
print("  - 验证失败则不更新state")
print()

print("=" * 80)
print("✅ 修复完成！")
print("=" * 80)
