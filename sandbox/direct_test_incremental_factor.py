"""
直接测试因子增量更新引擎
"""
import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from datetime import date, timedelta
from core.state_manager import StateManager
from engines.incremental.update_engine import IncrementalUpdater

print("=" * 80)
print("🚀 直接测试因子增量更新引擎")
print("=" * 80)

# 先恢复并设置状态，模拟需要更新的情况
StateManager.load()
original_raw_min60 = StateManager.get_last_update('raw_min60')

if original_raw_min60:
    test_date = date.fromisoformat(original_raw_min60) - timedelta(days=7)
    StateManager.set_last_update('raw_min60', original_raw_min60)  # 确保 raw 是最新的
    StateManager.set_last_update('factor_min60', test_date.isoformat())  # 但 factor 是旧的
    StateManager.save()
    
    print(f"📊 设置状态:")
    print(f"   raw_min60:    {original_raw_min60}")
    print(f"   factor_min60: {test_date}")
    print(f"\n🧪 现在应该能检测到需要更新 {test_date} ~ {original_raw_min60}")

print("\n" + "=" * 80)
print("开始执行增量更新...")
print("=" * 80)

success = IncrementalUpdater.update("min60", warmup_days=30, workers=2)

print("\n" + "=" * 80)
if success:
    print("✅ 增量更新成功！")
else:
    print("❌ 增量更新失败")
print("=" * 80)
