import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
import polars as pl

def debug_specific_factors():
    config = load_config()
    engine = RawEngine(config)
    
    raw_data = engine.load_all_stocks(restore_symbols=True)
    if not raw_data:
        print('No data found')
        return
    
    first_stock_code = list(raw_data.keys())[0]
    df_stock = raw_data[first_stock_code].copy()
    df_stock = df_stock.sort_values('date').reset_index(drop=True)
    
    pl_df = pl.from_pandas(df_stock)
    
    print('=' * 80)
    print('调试计算有问题的因子')
    print('=' * 80)
    
    from engines.factors_46 import (
        compute_dxqr, compute_kdj, compute_rsi, compute_mtm
    )
    
    print('\n--- compute_dxqr ---')
    try:
        result = compute_dxqr(pl_df)
        if result is not None:
            pd_result = result.to_pandas()
            print(f'Columns: {list(pd_result.columns)}')
            for col in ['qd', 'sd', 'zd']:
                if col in pd_result.columns:
                    non_nan = pd_result[col].notna().sum()
                    print(f'{col}: {non_nan}/{len(pd_result)}')
                    if non_nan > 0:
                        print(f'First 10 values:')
                        print(pd_result[col].head(10))
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print('\n--- compute_kdj ---')
    try:
        result = compute_kdj(pl_df)
        if result is not None:
            pd_result = result.to_pandas()
            print(f'Columns: {list(pd_result.columns)}')
            for col in ['k', 'd', 'j']:
                if col in pd_result.columns:
                    non_nan = pd_result[col].notna().sum()
                    print(f'{col}: {non_nan}/{len(pd_result)}')
                    if non_nan > 0:
                        print(f'First 10 values:')
                        print(pd_result[col].head(10))
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print('\n--- compute_rsi ---')
    try:
        result = compute_rsi(pl_df)
        if result is not None:
            pd_result = result.to_pandas()
            print(f'Columns: {list(pd_result.columns)}')
            for col in ['rsi1', 'rsi2', 'rsi3']:
                if col in pd_result.columns:
                    non_nan = pd_result[col].notna().sum()
                    print(f'{col}: {non_nan}/{len(pd_result)}')
                    if non_nan > 0:
                        print(f'First 10 values:')
                        print(pd_result[col].head(10))
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print('\n--- compute_mtm ---')
    try:
        result = compute_mtm(pl_df)
        if result is not None:
            pd_result = result.to_pandas()
            print(f'Columns: {list(pd_result.columns)}')
            for col in ['mtm', 'mtmma']:
                if col in pd_result.columns:
                    non_nan = pd_result[col].notna().sum()
                    print(f'{col}: {non_nan}/{len(pd_result)}')
                    if non_nan > 0:
                        print(f'First 10 values:')
                        print(pd_result[col].head(10))
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print('\n--- compute_ma ---')
    from engines.factors_46 import compute_ma
    try:
        result = compute_ma(pl_df)
        if result is not None:
            pd_result = result.to_pandas()
            print(f'Columns: {list(pd_result.columns)}')
            for col in ['ma5']:
                if col in pd_result.columns:
                    non_nan = pd_result[col].notna().sum()
                    print(f'{col}: {non_nan}/{len(pd_result)}')
                    if non_nan > 0:
                        print(f'First 10 values:')
                        print(pd_result[col].head(10))
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    debug_specific_factors()