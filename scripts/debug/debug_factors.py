import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
import polars as pl

def debug_individual_factors():
    """逐个调试因子计算"""
    print('=' * 80)
    print('逐个调试因子计算')
    print('=' * 80)
    
    config = load_config()
    engine = RawEngine(config)
    
    raw_data = engine.load_all_stocks(restore_symbols=True)
    if not raw_data:
        print('没有找到数据')
        return
    
    first_stock_code = list(raw_data.keys())[0]
    df_stock = raw_data[first_stock_code].copy()
    df_stock = df_stock.sort_values('date').reset_index(drop=True)
    
    print('\n股票代码:', first_stock_code)
    print('数据行数:', len(df_stock))
    
    # 转换为polars
    pl_df = pl.from_pandas(df_stock)
    
    # 逐个导入并测试因子
    print('\n' + '=' * 80)
    print('测试单个因子函数')
    print('=' * 80)
    
    from engines.factors_46 import (
        compute_zlcc, compute_dxqr, compute_bollinger, 
        compute_ma, compute_vol, compute_macd, compute_mtm,
        compute_cci, compute_dmi, compute_brar, compute_cr,
        compute_vr, compute_psy, compute_adtm, compute_kdj,
        compute_rsi
    )
    
    factor_functions = [
        ('compute_zlcc', compute_zlcc),
        ('compute_dxqr', compute_dxqr),
        ('compute_bollinger', compute_bollinger),
        ('compute_ma', compute_ma),
        ('compute_vol', compute_vol),
        ('compute_macd', compute_macd),
        ('compute_mtm', compute_mtm),
        ('compute_cci', compute_cci),
        ('compute_dmi', compute_dmi),
        ('compute_brar', compute_brar),
        ('compute_cr', compute_cr),
        ('compute_vr', compute_vr),
        ('compute_psy', compute_psy),
        ('compute_adtm', compute_adtm),
        ('compute_kdj', compute_kdj),
        ('compute_rsi', compute_rsi),
    ]
    
    for name, func in factor_functions:
        try:
            print(f'\n--- {name} ---')
            result = func(pl_df)
            if result is not None:
                print(f'  成功！列数: {len(result.columns)}')
                print(f'  列: {list(result.columns)}')
                
                # 检查每个因子列的有效性
                for col in result.columns:
                    if col not in ['stock_code', 'date', 'datetime']:
                        non_nan = result[col].not_nan().sum()
                        print(f'    {col}: {non_nan}/{len(result)} 有效')
            else:
                print(f'  返回None')
        except Exception as e:
            print(f'  异常: {str(e)}')
            import traceback
            traceback.print_exc()

def main():
    debug_individual_factors()

if __name__ == '__main__':
    main()