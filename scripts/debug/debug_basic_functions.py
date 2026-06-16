import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
import polars as pl

def debug_basic_functions():
    config = load_config()
    engine = RawEngine(config)
    
    raw_data = engine.load_all_stocks(restore_symbols=True)
    if not raw_data:
        print('No data found')
        return
    
    first_stock_code = list(raw_data.keys())[0]
    df_stock = raw_data[first_stock_code].copy()
    df_stock = df_stock.sort_values('date').reset_index(drop=True)
    
    print('=' * 80)
    print('调试基础计算函数')
    print('=' * 80)
    
    from engines.factors_46 import (
        _sma_tdx, _ema_tdx, _kdj_numba
    )
    
    close_arr = df_stock['close'].to_numpy()
    
    print(f'\n--- _ema_tdx (n=5) ---')
    try:
        result = _ema_tdx(close_arr, 5)
        print(f'Type: {type(result)}')
        print(f'First 20 values: {result[:20]}')
        print(f'Non-NaN: {np.sum(~np.isnan(result))}/{len(result)}')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print(f'\n--- _sma_tdx (n=3, m=1) ---')
    try:
        result = _sma_tdx(close_arr, 3, 1)
        print(f'Type: {type(result)}')
        print(f'First 20 values: {result[:20]}')
        print(f'Non-NaN: {np.sum(~np.isnan(result))}/{len(result)}')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print(f'\n--- _sma_tdx (n=5, m=1) on volume ---')
    try:
        vol_arr = df_stock['volume'].to_numpy()
        result = _sma_tdx(vol_arr, 5, 1)
        print(f'First 20 values: {result[:20]}')
        print(f'Non-NaN: {np.sum(~np.isnan(result))}/{len(result)}')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print(f'\n--- Debug kdj calculation ---')
    try:
        high_arr = df_stock['high'].to_numpy()
        low_arr = df_stock['low'].to_numpy()
        close_arr = df_stock['close'].to_numpy()
        k, d, j = _kdj_numba(high_arr, low_arr, close_arr, 9, 3, 3)
        print(f'k - Non-NaN: {np.sum(~np.isnan(k))}/{len(k)}')
        print(f'd - Non-NaN: {np.sum(~np.isnan(d))}/{len(d)}')
        print(f'j - Non-NaN: {np.sum(~np.isnan(j))}/{len(j)}')
        print(f'k - First 30 values: {k[:30]}')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    
    print(f'\n--- Debug dxqr components ---')
    try:
        close_arr = df_stock['close'].to_numpy()
        from engines.factors_46 import _ref_tdx
        ref_close = _ref_tdx(close_arr, 1)
        print(f'ref_close - First 20 values: {ref_close[:20]}')
        
        up = np.where(close_arr > ref_close, close_arr - ref_close, 0.0)
        print(f'up - First 20 values: {up[:20]}')
        
        from engines.factors_46 import _llv_tdx, _hhv_tdx
        llv27 = _llv_tdx(close_arr, 27)
        hhv27 = _hhv_tdx(close_arr, 27)
        print(f'llv27 - Non-NaN: {np.sum(~np.isnan(llv27))}/{len(llv27)}')
        print(f'llv27 - First 50 values: {llv27[:50]}')
        print(f'hhv27 - Non-NaN: {np.sum(~np.isnan(hhv27))}/{len(hhv27)}')
        print(f'hhv27 - First 50 values: {hhv27[:50]}')
        
        up_sma = _sma_tdx(up, 3, 1)
        print(f'up_sma - Non-NaN: {np.sum(~np.isnan(up_sma))}/{len(up_sma)}')
        print(f'up_sma - First 50 values: {up_sma[:50]}')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    debug_basic_functions()