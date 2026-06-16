#!/usr/bin/env python3
"""
全量因子缓存重建脚本
- 删除旧数据
- 计时重建
- 验证完成
"""
import sys
import os
import time
import shutil
from pathlib import Path

sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
from datahub import DataHub
from utils.logger import AlphaLogger

logger = AlphaLogger('build_factors')

def main():
    config = load_config()
    
    print("=" * 100)
    print("全量因子缓存重建")
    print("=" * 100)
    print()
    
    factors_path = Path(config['storage']['factors_path'])
    
    # 清理旧数据
    print("1. 清理旧的因子缓存...")
    if factors_path.exists():
        try:
            shutil.rmtree(factors_path)
            print("✅ 清理完成")
        except Exception as e:
            print(f"❌ 清理失败: {e}")
            return 1
    else:
        print("✅ 无旧数据需要清理")
    print()
    
    dh = DataHub(config)
    
    # 开始计时
    print("2. 开始重建因子缓存...")
    start_time = time.time()
    
    try:
        dh.rebuild('factor', 'daily', confirm=True)
        
        end_time = time.time()
        elapsed = end_time - start_time
        elapsed_min = elapsed / 60
        elapsed_hour = elapsed / 3600
        
        print()
        print("=" * 100)
        print("重建完成！")
        print(f"总耗时: {elapsed:.2f} 秒 = {elapsed_min:.2f} 分钟 = {elapsed_hour:.2f} 小时")
        print("=" * 100)
        print()
        
        # 简单验证一下生成的数据
        print("3. 简单验证生成的因子缓存...")
        factors_dir = factors_path / 'daily'
        if factors_dir.exists():
            num_years = 0
            for year_dir in sorted(factors_dir.glob('year=*')):
                num_months = len(list(year_dir.glob('month=*')))
                print(f"  {year_dir.name}: {num_months} 个月")
                num_years += 1
            print()
            print(f"✅ 共 {num_years} 年数据")
    
    except Exception as e:
        logger.error(f"重建过程出错: {e}")
        print(f"❌ 重建过程出错: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
