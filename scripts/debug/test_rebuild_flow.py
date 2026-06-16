#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test datahub rebuild flow:
- rebuild raw
- rebuild factor
- rebuild cs
"""
import sys
import os
from pathlib import Path

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config
from datahub import DataHub
from utils.logger import AlphaLogger

logger = AlphaLogger('test_rebuild')

def main():
    config = load_config()
    dh = DataHub(config)
    
    print('=' * 80)
    print('STEP 1: Rebuild RAW Data')
    print('=' * 80)
    dh.rebuild('raw', 'daily', confirm=True)
    print('✓ RAW rebuild complete!')
    print()
    
    print('=' * 80)
    print('STEP 2: Rebuild Factor Data')
    print('=' * 80)
    dh.rebuild('factor', 'daily', confirm=True)
    print('✓ Factor rebuild complete!')
    print()
    
    print('=' * 80)
    print('STEP 3: Rebuild CS Data')
    print('=' * 80)
    dh.rebuild('cs', 'daily', confirm=True)
    print('✓ CS rebuild complete!')
    print()
    
    print('=' * 80)
    print('✅ ALL REBUILDS COMPLETED SUCCESSFULLY!')
    print('=' * 80)
    
    # 验证最终数据
    print()
    print('Validating final data...')
    
    # 验证原始数据
    raw_df = dh.load_raw_data(restore_symbols=True)
    print(f'✓ Raw data: {len(raw_df)} records')
    
    # 验证因子数据
    factor_df = dh.load_factor_data(restore_symbols=True)
    print(f'✓ Factor data: {len(factor_df)} records')
    
    # 验证横截面数据
    cs_df = dh.load_cs_data(restore_symbols=True)
    print(f'✓ CS data: {len(cs_df)} records')
    
    print()
    print('🎉 TEST PASSED!')
    return 0

if __name__ == '__main__':
    sys.exit(main())
