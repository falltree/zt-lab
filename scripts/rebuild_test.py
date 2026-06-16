#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试和执行rebuild
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from engines.raw_engine import RawEngine

def main():
    print('=' * 80)
    print('🔨 测试Raw Engine')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 创建RawEngine
    raw_engine = RawEngine(config)
    
    # 测试查找文件
    print('\n📂 查找daily文件...')
    daily_files = raw_engine._find_tdx_files('daily')
    print(f'找到 {len(daily_files)} 个daily文件')
    
    print('\n📂 查找min60文件...')
    min60_files = raw_engine._find_tdx_files('min60')
    print(f'找到 {len(min60_files)} 个min60文件')
    
    if len(daily_files) == 0 and len(min60_files) == 0:
        print('\n❌ 没有找到文件，让我看看tdxraw目录的结构...')
        import os
        tdx_path = config.get('data_source', {}).get('tdx_path', '.')
        print(f'tdx_path: {tdx_path}')
        print(f'目录内容:')
        for item in os.listdir(tdx_path):
            print(f'  - {item}')
        
        # 尝试手动查找文件
        print('\n🔍 尝试查找daily目录下的文件...')
        daily_dir = os.path.join(tdx_path, 'daily')
        if os.path.exists(daily_dir):
            import glob
            txt_files = glob.glob(os.path.join(daily_dir, '*.txt'))
            print(f'在 {daily_dir} 找到 {len(txt_files)} 个txt文件')
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
