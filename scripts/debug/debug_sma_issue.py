import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine

def debug_sma_issue():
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
    print('Debug _sma_tdx with NaN values')
    print('=' * 80)
    
    from engines.factors_46 import (
        _llv_tdx, _hhv_tdx, _sma_tdx
    )
    
    # Let's make a test case
    test_arr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.float64)
    result = _sma_tdx(test_arr, 3, 1)
    print(f'\nTest 1: No NaN')
    print(f'Input: {test_arr}')
    print(f'Output: {result}')
    
    # Now test with NaN values
    test_arr2 = np.array([np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 64.73, 55.91, 93.54, 82.99], dtype=np.float64)
    result2 = _sma_tdx(test_arr2, 3, 1)
    print(f'\nTest 2: With initial NaN')
    print(f'Input: {test_arr2}')
    print(f'Output: {result2}')
    
    # Step-by-step manual calculation
    print(f'\n--- Manual calculation of SMA ---')
    n = 3
    m = 1
    rsv = test_arr2
    k_manual = np.zeros(len(rsv))
    k_manual[:] = np.nan
    if len(rsv) < n:
        pass
    else:
        # Find first non-NaN index
        first_valid = np.argmax(~np.isnan(rsv))
        print(f'First valid index: {first_valid}')
        
        # Initialize with first valid value
        k_manual[first_valid] = rsv[first_valid]
        
        alpha = m / n
        for i in range(first_valid + 1, len(rsv)):
            if np.isnan(rsv[i]):
                k_manual[i] = k_manual[i-1]
            else:
                k_manual[i] = alpha * rsv[i] + (1 - alpha) * k_manual[i-1]
    
    print(f'Manual k: {k_manual}')
    
    # Now let's debug inside _sma_tdx with the actual array
    from engines.factors_46 import _sma_tdx
    
    # Calculate step by step the real case
    high_arr = df_stock['high'].to_numpy()
    low_arr = df_stock['low'].to_numpy()
    close_arr = df_stock['close'].to_numpy()
    
    llv = _llv_tdx(low_arr, 9)
    hhv = _hhv_tdx(high_arr, 9)
    rsv_real = np.zeros(len(close_arr))
    rsv_real[:] = np.nan
    for i in range(len(close_arr)):
        llv_val = llv[i]
        hhv_val = hhv[i]
        if not (np.isnan(llv_val) or np.isnan(hhv_val) or hhv_val == llv_val):
            rsv_real[i] = (close_arr[i] - llv_val) / (hhv_val - llv_val) * 100.0
    
    print(f'\nReal RSV first 20: {rsv_real[:20]}')
    
    k_real = _sma_tdx(rsv_real, 3, 1)
    print(f'_sma_tdx result (first 20): {k_real[:20]}')
    
    # Now test with a very simple fix
    print(f'\n--- Testing a fix for _sma_tdx ---')
    
    def _sma_tdx_fixed(arr, n, m):
        result = np.zeros(len(arr))
        result[:] = np.nan
        if len(arr) < n:
            return result
        
        # Find the first valid index
        first_valid = -1
        for i in range(len(arr)):
            if not np.isnan(arr[i]):
                first_valid = i
                break
        
        if first_valid == -1:
            return result
        
        alpha = m / n
        result[first_valid] = arr[first_valid]
        
        for i in range(first_valid + 1, len(arr)):
            if np.isnan(arr[i]):
                result[i] = result[i-1] if not np.isnan(result[i-1]) else np.nan
            else:
                prev_result = result[i-1]
                if np.isnan(prev_result):
                    result[i] = arr[i]
                else:
                    result[i] = alpha * arr[i] + (1 - alpha) * prev_result
        
        return result
    
    k_fixed = _sma_tdx_fixed(rsv_real, 3, 1)
    print(f'Fixed SMA result (first 30): {k_fixed[:30]}')
    print(f'Fixed non-NaN: {np.sum(~np.isnan(k_fixed))}')

if __name__ == '__main__':
    debug_sma_issue()