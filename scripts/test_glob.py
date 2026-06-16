#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试glob为什么没有找到文件
"""
import sys
import os
import glob

def main():
    print('=' * 80)
    print('🔍 测试glob查找')
    print('=' * 80)
    
    tdx_path = '/home/falltree/tdxraw'
    file_pattern = '*.txt'
    
    print(f'\n测试1: 直接在tdx_path下查找{file_pattern}...')
    files1 = glob.glob(os.path.join(tdx_path, file_pattern))
    print(f'找到 {len(files1)} 个文件')
    
    print(f'\n测试2: 递归查找{file_pattern}...')
    search_pattern = os.path.join(tdx_path, '**', file_pattern)
    print(f'search_pattern: {search_pattern}')
    files2 = glob.glob(search_pattern, recursive=True)
    print(f'找到 {len(files2)} 个文件')
    if files2:
        print(f'前5个文件: {files2[:5]}')
    
    print(f'\n测试3: 直接在daily目录下查找...')
    daily_dir = os.path.join(tdx_path, 'daily')
    files3 = glob.glob(os.path.join(daily_dir, '*.txt'))
    print(f'找到 {len(files3)} 个文件')
    if files3:
        print(f'前5个文件: {files3[:5]}')
    
    print(f'\n测试4: 检查tdxraw/daily/目录内容...')
    if os.path.exists(daily_dir):
        items = os.listdir(daily_dir)
        print(f'目录项数: {len(items)}')
        print(f'前10项: {items[:10]}')
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
