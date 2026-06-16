#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速训练脚本 - 直接调用TrainHub的方法
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
import importlib.util

# 直接导入
spec = importlib.util.spec_from_file_location("trainhub", str(Path(__file__).parent.parent / "trainhub.py.backup"))
if spec:
    trainhub = importlib.util.module_from_spec(spec)
    sys.modules["trainhub"] = trainhub
    spec.loader.exec_module(trainhub)
    TrainHub = trainhub.TrainHub
else:
    from trainhub import TrainHub

def main():
    print('=' * 80)
    print('🚀 开始快速训练')
    print('=' * 80)
    
    # 加载配置
    config = load_config()
    
    # 创建TrainHub
    th = TrainHub(config)
    
    # 先列出可用方法
    print('\n📋 可用方法:')
    methods = [m for m in dir(th) if not m.startswith('_') and callable(getattr(th, m))]
    for m in sorted(methods):
        print(f'  - {m}')
    
    # 尝试运行lgb_ranker_nextgen
    print('\n🏃 尝试运行 run_lgb_ranker_nextgen ...')
    try:
        result = th.run_lgb_ranker_nextgen(
            train_range="2024~2025",
            test_range="2026"
        )
        print(f'\n✅ 训练完成！')
        if result:
            print(f'结果: {result}')
    except Exception as e:
        print(f'\n❌ 错误: {e}')
        import traceback
        traceback.print_exc()
        return False
    
    # 尝试预测
    print('\n🔮 尝试预测...')
    try:
        predict_result = th._run_predict(model='lgb_rank_nextgen')
        print(f'\n✅ 预测完成！')
        if predict_result:
            print(f'结果: {predict_result}')
    except Exception as e:
        print(f'\n❌ 预测错误: {e}')
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
