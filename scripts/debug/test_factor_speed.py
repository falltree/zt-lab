#!/usr/bin/env python3
"""测试优化后的因子计算速度"""
import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')
from utils.config import load_config
from engines.factor_engine import FactorEngine
import time

def main():
    config = load_config()
    engine = FactorEngine(config)
    
    print("=" * 60)
    print("优化后的FactorEngine测试")
    print("=" * 60)
    print()
    
    start_time = time.time()
    
    # 先清理旧数据（可选）
    import shutil
    factor_path = config['storage']['factors_path']
    if os.path.exists(factor_path):
        print(f"清理旧因子数据: {factor_path}")
        shutil.rmtree(factor_path)
    
    # 开始重建
    print("\n开始重建因子...")
    success = engine.rebuild_factors(freq='daily', confirm=True)
    
    elapsed = time.time() - start_time
    
    print()
    print("=" * 60)
    print(f"✓ 完成！总耗时: {elapsed:.2f} 秒")
    print(f"  ({elapsed/60:.2f} 分钟)")
    print(f"  状态: {'成功' if success else '失败'}")
    print("=" * 60)

if __name__ == "__main__":
    main()
