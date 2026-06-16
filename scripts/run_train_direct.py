#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接调用训练方法
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from trainhub import TrainHub


def main():
    print('=' * 80)
    print('🚀 开始训练任务 (直接调用)')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 创建TrainHub
    th = TrainHub(config)
    
    # ========== 第一阶段：训练 ==========
    print('\n' + '=' * 80)
    print('📊 第一阶段：训练模型')
    print('=' * 80)
    
    try:
        # 直接调用方法
        result = th.run_lgb_ranker_nextgen(
            train_range="2024~2025",
            test_range="2026"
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
        predict_result = th._run_predict(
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
