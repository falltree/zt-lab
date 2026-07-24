"""
测试修复后的增量检测
"""
import sys
import os
from pathlib import Path
from datetime import date, timedelta

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.state_manager import StateManager
from engines.incremental.update_engine import IncrementalDetector


def main():
    print("=" * 80)
    print("🧪 测试修复后的增量检测")
    print("=" * 80)
    
    StateManager.load()
    
    print(f"\n📊 当前状态:")
    print(f"  factor_daily:  {StateManager.get_last_update('factor_daily')}")
    print(f"  factor_min60: {StateManager.get_last_update('factor_min60')}")
    print(f"  raw_daily:     {StateManager.get_last_update('raw_daily')}")
    print(f"  raw_min60:     {StateManager.get_last_update('raw_min60')}")
    
    print(f"\n1️⃣  检测 min60 新日期...")
    new_dates = IncrementalDetector.detect_new_dates("min60")
    print(f"\n   结果: {len(new_dates)} 个新日期")
    if new_dates:
        print(f"   范围: {new_dates[0]} ~ {new_dates[-1]}")
        
        print(f"\n2️⃣  计算受影响分区...")
        partitions = IncrementalDetector.get_affected_partitions("min60", new_dates, warmup_days=30)
        print(f"\n   受影响: {len(partitions)} 个分区")
        for y, m in partitions:
            print(f"    - {y}-{m:02d}")
    
    print("\n✅ 检测测试完成！")


if __name__ == '__main__':
    main()
