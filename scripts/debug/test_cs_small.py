#!/usr/bin/env python3
"""小范围CS测试（2026年1月）"""
import sys
import os
import shutil
import time
sys.path.insert(0, '/home/falltree/zt-lab')
from utils.config import load_config
from engines.cs_engine import CSEngine
import polars as pl

def main():
    config = load_config()
    cs_engine = CSEngine(config)

    print(f"{'='*70}")
    print(f"CS Engine Test - 2026年1月 Only")
    print(f"{'='*70}")

    # Step 1: Load factors and slice 2026 year 1 month
    print("\nStep 1: Loading factors for 2026 Jan")
    factor_df = cs_engine.load_all_factors('daily')
    if factor_df is None:
        print("No data!")
        return

    test_df = factor_df.filter(
        (pl.col('date') >= pl.date(2026, 1, 1)) &
        (pl.col('date') <= pl.date(2026, 1, 31))
    )
    print(f"✓ Loaded {len(test_df)} records for 2026 Jan")

    # Step 2: Build cross-sections
    print(f"\nStep 2: Building cross-sections...")
    start = time.time()
    cs_df = cs_engine.build_all_cross_sections(test_df)
    duration = time.time() - start
    print(f"✓ Done in {duration:.2f} seconds")

    # Step 3: Save only this month
    test_cs_dir = os.path.join(config['storage']['cs_path'], 'daily', 'year=2026', 'month=01')
    if os.path.exists(test_cs_dir):
        shutil.rmtree(test_cs_dir)
    
    cs_engine.save_cross_sections(cs_df, 'daily')
    print(f"✓ Saved to {test_cs_dir}")

    # Step 4: Verify saved data
    print(f"\nStep 4: Verifying...")
    loaded = cs_engine.load_cross_sections('daily')
    if loaded is not None:
        print(f"✓ Loaded back {len(loaded)} total records")
        test_loaded = loaded.filter(
            (pl.col('date') >= pl.date(2026, 1, 1)) &
            (pl.col('date') <= pl.date(2026, 1, 31))
        )
        print(f"   2026 Jan has {len(test_loaded)} records")
        
        # Check we have rank and std columns
        print(f"\nSample records:")
        print(loaded.columns[:20])
        print(f"\n✅ All columns count: {len(loaded.columns)}")
    else:
        print("Load failed!")


if __name__ == "__main__":
    main()
