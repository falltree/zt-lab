#!/usr/bin/env python3
"""测试优化版CS引擎"""
import sys
import os
import shutil
sys.path.insert(0, '/home/falltree/zt-lab')
from utils.config import load_config
from engines.cs_engine import CSEngine
import time

def main():
    config = load_config()
    cs_engine = CSEngine(config)

    # 步骤1: 清理旧的CS数据（只清理一个小范围，避免全部清理）
    test_cs_path = os.path.join(config['storage']['cs_path'], 'daily', 'year=2026')
    if os.path.exists(test_cs_path):
        shutil.rmtree(test_cs_path)
        print(f"✅ Cleaned test CS path: {test_cs_path}")

    # 步骤2: 先尝试加载少量数据测试
    print(f"\n{'='*60}")
    print("Step 1: Loading factors...")
    print(f"{'='*60}")
    factor_df = cs_engine.load_all_factors('daily')
    if factor_df is None:
        print("❌ No factor data!")
        return

    # 测试：只取2026年1月的小范围数据测试
    print(f"\nTotal factors loaded: {len(factor_df)}")
    
    # 取2026年1月的小范围测试
    test_df = factor_df.filter(
        (pl.col('date') >= pl.date(2026, 1, 1)) & 
        (pl.col('date') <= pl.date(2026, 1, 10))
    )
    
    print(f"Test data (2026-01-01 ~ 2026-01-10): {len(test_df)} records")

    print(f"\n{'='*60}")
    print("Step 2: Building cross-sections...")
    print(f"{'='*60}")
    start = time.time()
    cs_df = cs_engine.build_all_cross_sections(test_df)
    print(f"✓ Cross-sections built in {time.time() - start:.2f} seconds")
    
    print(f"Output columns: {len(cs_df.columns)} columns")
    print(f"Sample output (5 columns, first 3 records):")
    print(cs_df.select(cs_df.columns[:10]).head(3))
    print(f"\n✅ Small test passed!")

    print(f"\n{'='*60}")
    print("Step 3: Full rebuild? (y/n)")
    print(f"{'='*60}")
    
    choice = input("Do you want to proceed to full CS rebuild? (y/n): ").lower()
    if choice == 'y':
        print("\n\nNow starting full CS rebuild...")
        cs_engine.rebuild_cs_efficient('daily', confirm=True)
    else:
        print("OK, no full rebuild yet.")


if __name__ == "__main__":
    import polars as pl
    main()
