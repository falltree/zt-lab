#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试TrainHub
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from trainhub import TrainHub

def main():
    print('=' * 80)
    print('🔍 测试TrainHub')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 创建TrainHub
    th = TrainHub(config)
    
    # 列出所有方法
    print('\n📋 TrainHub所有方法:')
    methods = [m for m in dir(th) if not m.startswith('_')]
    for m in sorted(methods):
        print(f'  - {m}')
    
    # 检查特定方法
    print('\n🔍 检查特定方法:')
    check_methods = ['run_lgb_ranker_nextgen', 'run_lgb_ranker', 'run']
    for m in check_methods:
        has_method = hasattr(th, m)
        print(f'  {m}: {"✓ 存在" if has_method else "✗ 不存在"}')
        if has_method:
            method = getattr(th, m)
            print(f'    类型: {type(method)}')
            print(f'    可调用: {callable(method)}')
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
