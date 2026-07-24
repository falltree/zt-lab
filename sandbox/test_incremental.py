"""
测试新的工业级增量更新引擎
"""
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from datetime import date, timedelta
from core.state_manager import StateManager
from engines.incremental.update_engine import IncrementalDetector

def test_incremental_detection():
    """测试增量检测功能"""
    print("=" * 80)
    print("🧪 测试增量检测功能")
    print("=" * 80)
    
    # 1. 测试获取原始数据日期范围
    print("\n1️⃣ 测试获取原始数据日期范围:")
    for freq in ["daily", "min60"]:
        first_date, last_date = IncrementalDetector.get_raw_date_range(freq)
        print(f"   {freq}:")
        print(f"      最早日期: {first_date}")
        print(f"      最新日期: {last_date}")
    
    # 2. 测试检测新增日期
    print("\n2️⃣ 测试检测新增日期:")
    
    # 先保存当前状态
    StateManager.load()
    original_daily = StateManager.get_last_update("raw_daily")
    original_min60 = StateManager.get_last_update("raw_min60")
    
    print(f"   当前状态:")
    print(f"      raw_daily: {original_daily}")
    print(f"      raw_min60: {original_min60}")
    
    # 模拟一个早一点的日期来测试检测功能
    print("\n   模拟过去的状态日期...")
    _, daily_last = IncrementalDetector.get_raw_date_range("daily")
    if daily_last:
        test_date = daily_last - timedelta(days=30)
        StateManager.set_last_update("raw_daily", test_date.isoformat())
        StateManager.save()
        
        print(f"   设置 raw_daily 状态为: {test_date}")
        
        # 检测新增
        new_dates = IncrementalDetector.detect_new_dates("daily")
        print(f"   检测到 {len(new_dates)} 个新增日期")
        
        if new_dates:
            print(f"   范围: {new_dates[0]} ~ {new_dates[-1]}")
    
    # 3. 测试获取受影响分区
    print("\n3️⃣ 测试获取受影响分区:")
    
    # 找一些测试日期
    _, min60_last = IncrementalDetector.get_raw_date_range("min60")
    if min60_last:
        test_new_dates = [min60_last - timedelta(days=7), min60_last]
        affected = IncrementalDetector.get_affected_partitions("min60", test_new_dates, warmup_days=30)
        print(f"   测试日期: {test_new_dates}")
        print(f"   受影响分区: {affected}")
    
    # 恢复原始状态
    if original_daily:
        StateManager.set_last_update("raw_daily", original_daily)
    if original_min60:
        StateManager.set_last_update("raw_min60", original_min60)
    StateManager.save()
    
    print("\n✅ 增量检测测试完成！")

if __name__ == "__main__":
    test_incremental_detection()
