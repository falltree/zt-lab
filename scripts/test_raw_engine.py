#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试RawEngine
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from engines.raw_engine import RawEngine

def main():
    print('=' * 80)
    print('🔍 测试RawEngine')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 创建RawEngine
    raw_engine = RawEngine(config)
    
    print(f'\n📁 tdx_path: {raw_engine.tdx_path}')
    print(f'📁 file_pattern: {raw_engine.file_pattern}')
    print(f'📁 recursive: {raw_engine.recursive}')
    
    # 测试查找文件
    print('\n🔍 查找daily文件...')
    daily_files = raw_engine._find_tdx_files('daily')
    print(f'找到 {len(daily_files)} 个daily文件')
    if len(daily_files) > 0:
        print(f'前3个文件:')
        for f in daily_files[:3]:
            print(f'  - {f}')
    
    print('\n🔍 查找min60文件...')
    min60_files = raw_engine._find_tdx_files('min60')
    print(f'找到 {len(min60_files)} 个min60文件')
    if len(min60_files) > 0:
        print(f'前3个文件:')
        for f in min60_files[:3]:
            print(f'  - {f}')
    
    # 手动测试glob
    print('\n🔍 手动测试glob...')
    import os
    import glob
    test_pattern = os.path.join(raw_engine.tdx_path, '**', '*.txt')
    print(f'test_pattern: {test_pattern}')
    all_txt_files = glob.glob(test_pattern, recursive=True)
    print(f'找到 {len(all_txt_files)} 个txt文件')
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
