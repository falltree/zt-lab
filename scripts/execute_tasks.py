#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
执行用户要求的任务：
1. 数据已经存在，跳过rebuild
2. 执行训练 th.run(stage="train", model="lgb_rank_nextgen", train_range=("2024-01-01", "2025-12-31"), test_range=("2026-01-01", "2026-04-30"))
3. 执行预测 th.run(stage="predict", model="lgb_rank_nextgen")
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from trainhub import TrainHub

def main():
    print('=' * 80)
    print('🚀 开始执行任务')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 第一阶段：执行训练
    print('\n' + '=' * 80)
    print('🏃 第一阶段：训练模型 (lgb_rank_nextgen)')
    print('=' * 80)
    
    try:
        th = TrainHub(config)
        
        # 列出可用方法
        print('\n📋 TrainHub 可用方法:')
        methods = [m for m in dir(th) if not m.startswith('_') and callable(getattr(th, m))]
        for m in sorted(methods):
            print(f'  - {m}')
        
        # 先尝试直接调用 run_lgb_ranker_nextgen
        print('\n🏃 开始训练...')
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
    
    # 第二阶段：执行预测
    print('\n' + '=' * 80)
    print('🔮 第二阶段：预测最新数据')
    print('=' * 80)
    
    try:
        predict_result = th._run_predict(model='lgb_rank_nextgen')
        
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
