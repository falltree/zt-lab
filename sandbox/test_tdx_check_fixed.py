"""
测试修复后的增量检测（直接检查原始通达信txt）
"""
import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.state_manager import StateManager
from engines.incremental.update_engine import IncrementalDetector


def main():
    print("=" * 80)
    print("🧪 测试修复后的增量检测（检查原始通达信TXT）")
    print("=" * 80)
    
    StateManager.load()
    
    print(f"\n📊 当前状态:")
    print(f"  factor_daily:  {StateManager.get_last_update('factor_daily')}")
    print(f"  factor_min60: {StateManager.get_last_update('factor_min60')}")
    
    print(f"\n1️⃣  检查 min60 原始通达信TXT最新日期...")
    tdx_latest_min60 = IncrementalDetector._get_tdx_latest_date("min60")
    print(f"\n   结果: {tdx_latest_min60}")
    
    print(f"\n2️⃣  检查 daily 原始通达信TXT最新日期...")
    tdx_latest_daily = IncrementalDetector._get_tdx_latest_date("daily")
    print(f"\n   结果: {tdx_latest_daily}")
    
    print(f"\n3️⃣  检测 min60 新增日期...")
    new_dates_min60 = IncrementalDetector.detect_new_dates("min60")
    print(f"\n   结果: {len(new_dates_min60)} 个新日期")
    if new_dates_min60:
        print(f"   范围: {new_dates_min60[0]} ~ {new_dates_min60[-1]}")
    
    print("\n✅ 检查原始通达信TXT文件测试完成！")


if __name__ == '__main__':
    main()
