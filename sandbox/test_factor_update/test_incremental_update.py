#!/usr/bin/env python3
"""
测试增量更新逻辑 - 仅使用少量股票进行验证
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import polars as pl
from engines.factors.factor_engine import FactorEngine
from core.path_guard import PathGuard

def test_incremental_update():
    print("=" * 60)
    print("测试增量更新逻辑")
    print("=" * 60)
    
    test_symbols = ["002460", "002956", "300419", "300955"]
    
    print(f"\n测试股票: {test_symbols}")
    from engines.factors import factor_engine
    print(f"并行配置: N_WORKERS={factor_engine.N_WORKERS}, STOCKS_PER_WORKER={factor_engine.STOCKS_PER_WORKER}")
    print(f"回溯天数: {FactorEngine._get_backtrack_days()}")
    print(f"最大窗口: {FactorEngine._get_max_window_size()}")
    
    print("\n--- 测试1: 加载少量股票数据 ---")
    try:
        df = FactorEngine._load_stock_data_for_symbols(test_symbols, "daily")
        print(f"加载成功: {len(df):,} 条记录")
        print(f"日期范围: {df['date'].min()} 至 {df['date'].max()}")
        print(f"股票数量: {df['symbol'].n_unique()}")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return False
    
    print("\n--- 测试2: 验证因子计算 ---")
    try:
        from engines.factors.validated_factor_calculator import get_calculator
        calculator = get_calculator()
        df_factors = calculator.compute_all_factors(df)
        print(f"因子计算成功: {len(df_factors):,} 条记录")
        print(f"因子列: {[c for c in df_factors.columns if c not in ['symbol', 'date']]}")
    except Exception as e:
        print(f"❌ 因子计算失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n--- 测试3: 验证增量数据加载 ---")
    try:
        from datetime import datetime, timedelta
        backtrack_to = datetime(2026, 1, 1)
        df_inc = FactorEngine._load_stock_data_for_symbols_incremental(test_symbols, "daily", backtrack_to)
        print(f"增量加载成功: {len(df_inc):,} 条记录")
        print(f"日期范围: {df_inc['date'].min()} 至 {df_inc['date'].max()}")
    except Exception as e:
        print(f"❌ 增量加载失败: {e}")
        return False
    
    print("\n✅ 所有测试通过!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = test_incremental_update()
    sys.exit(0 if success else 1)