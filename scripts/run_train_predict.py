#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练和预测脚本
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from trainhub import TrainHub
from datetime import datetime


def main():
    print('=' * 80)
    print('🚀 开始训练任务')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 创建TrainHub
    th = TrainHub(config)
    
    # ========== 第一阶段：训练 ==========
    print('\n' + '=' * 80)
    print('📊 第一阶段：训练模型')
    print('=' * 80)
    
    # 训练模型 - 指定训练和测试范围（只需要年份）
    train_range_str = "2024~2025"
    test_range_str = "2026"
    
    print(f'\n训练范围: {train_range_str}')
    print(f'测试范围: {test_range_str}')
    
    try:
        result = th.run(
            stage='train',
            model='lgb_rank_nextgen',
            train_range=train_range_str,
            test_range=test_range_str
        )
        
        print(f'\n✅ 训练完成！')
        if result:
            print(f'结果: {result}')
            
    except Exception as e:
        print(f'\n❌ 训练出错: {e}')
        import traceback
        traceback.print_exc()
        return False
    
    # ========== 第二阶段：预测 ==========
    print('\n' + '=' * 80)
    print('🔮 第二阶段：预测')
    print('=' * 80)
    
    try:
        predict_result = th.run(
            stage='predict',
            model='lgb_rank_nextgen'
        )
        
        print(f'\n✅ 预测完成！')
        if predict_result:
            print(f'结果: {predict_result}')
            
    except Exception as e:
        print(f'\n❌ 预测出错: {e}')
        import traceback
        traceback.print_exc()
        return False
    
    print('\n' + '=' * 80)
    print('🎉 所有任务完成！')
    print('=' * 80)
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
