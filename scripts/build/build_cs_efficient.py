#!/usr/bin/env python3
"""高效版全量CS重建"""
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
    print(f"Starting FULL CS Rebuild - Efficient Mode")
    print(f"{'='*70}")

    # 步骤1: 清理旧的CS数据
    cs_path = os.path.join(config['storage']['cs_path'], 'daily')
    if os.path.exists(cs_path):
        print(f"\nCleaning old CS data: {cs_path}")
        shutil.rmtree(cs_path)
        print(f"✅ Old CS cleaned")

    # 开始计时
    start_time_total = time.time()

    # 全量重建
    print(f"\nStarting CS rebuild process...")
    success = cs_engine.rebuild_cs_efficient('daily', confirm=True)

    # 结束计时
    total_time = time.time() - start_time_total

    print(f"\n{'='*70}")
    if success:
        print(f"✅ FULL CS Rebuild COMPLETED!")
        print(f"   Total elapsed: {total_time:.2f} seconds")
        print(f"   ({total_time / 60:.2f} minutes)")
    else:
        print(f"❌ CS Rebuild FAILED")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
