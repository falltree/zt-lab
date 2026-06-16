#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
继续执行rebuild任务
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from datahub import DataHub

def main():
    print('=' * 80)
    print('🚀 继续执行Rebuild任务')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 创建DataHub
    dh = DataHub(config)
    
    # 阶段1: Rebuild daily (仅factors和cs，raw已完成)
    print('\n' + '=' * 80)
    print('🔨 阶段1: Rebuild Daily Factors & CS')
    print('=' * 80)
    try:
        dh.rebuild('factors', 'daily', confirm=True)
        print('\n✅ Daily Factors Rebuild 完成！')
        
        dh.rebuild('cs', 'daily', confirm=True)
        print('\n✅ Daily CS Rebuild 完成！')
    except Exception as e:
        print(f'\n❌ Daily Rebuild 失败: {e}')
        import traceback
        traceback.print_exc()
        return False
    
    # 阶段2: Rebuild min60
    print('\n' + '=' * 80)
    print('🔨 阶段2: Rebuild Min60')
    print('=' * 80)
    try:
        dh.rebuild('all', 'min60', confirm=True)
        print('\n✅ Min60 Rebuild 完成！')
    except Exception as e:
        print(f'\n❌ Min60 Rebuild 失败: {e}')
        import traceback
        traceback.print_exc()
        return False
    
    print('\n' + '=' * 80)
    print('🎉 所有Rebuild完成！')
    print('=' * 80)
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
