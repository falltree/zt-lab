import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine

def debug_kdj_step_by_step():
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
    print('Step-by-step kdj calculation')
    print('=' * 80)
    
    from engines.factors_46 import (
        _llv_tdx, _hhv_tdx, _sma_tdx
    )
    
    high_arr = df_stock['high'].to_numpy()
    low_arr = df_stock['low'].to_numpy()
    close_arr = df_stock['close'].to_numpy()
    
    # Step 1: Calculate llv and hhv
    llv = _llv_tdx(low_arr, 9)
    hhv = _hhv_tdx(high_arr, 9)
    print(f'\nStep 1: LLV and HHV')
    print(f'  LLV non-nan: {np.sum(~np.isnan(llv))}')
    print(f'  HHV non-nan: {np.sum(~np.isnan(hhv))}')
    print(f'  First 20 LLV: {llv[:20]}')
    print(f'  First 20 HHV: {hhv[:20]}')
    
    # Step 2: Calculate RSV
    n = len(close_arr)
    rsv = np.zeros(n)
    rsv[:] = np.nan
    for i in range(n):
        llv_val = llv[i]
        hhv_val = hhv[i]
        if not (np.isnan(llv_val) or np.isnan(hhv_val) or hhv_val == llv_val):
            rsv[i] = (close_arr[i] - llv_val) / (hhv_val - llv_val) * 100.0
    
    print(f'\nStep 2: RSV')
    print(f'  RSV non-nan: {np.sum(~np.isnan(rsv))}')
    print(f'  First 30 RSV: {rsv[:30]}')
    
    # Step 3: Calculate K (SMA of RSV)
    k = _sma_tdx(rsv, 3, 1)
    print(f'\nStep 3: K (SMA of RSV)')
    print(f'  K non-nan: {np.sum(~np.isnan(k))}')
    print(f'  First 30 K: {k[:30]}')
    
    # Step 4: Calculate D (SMA of K)
    d = _sma_tdx(k, 3, 1)
    print(f'\nStep 4: D (SMA of K)')
    print(f'  D non-nan: {np.sum(~np.isnan(d))}')
    print(f'  First 30 D: {d[:30]}')
    
    # Step 5: Calculate J
    j = 3 * k - 2 * d
    print(f'\nStep 5: J')
    print(f'  J non-nan: {np.sum(~np.isnan(j))}')
    print(f'  First 30 J: {j[:30]}')
    
    # Now let's see what happens in original numba function
    print(f'\n--- Testing original numba function ---')
    from engines.factors_46 import _kdj_numba
    try:
        k_numba, d_numba, j_numba = _kdj_numba(high_arr, low_arr, close_arr, 9, 3, 3)
        print(f'numba k non-nan: {np.sum(~np.isnan(k_numba))}')
        print(f'numba k first 30: {k_numba[:30]}')
        
        # Find the difference
        print(f'\nDifference between manual k and numba k:')
        diff = np.abs(k - k_numba)
        print(f'First 30 diff: {diff[:30]}')
        print(f'Max diff: {np.nanmax(diff)}')
    except Exception as e:
        print(f'Error in numba: {e}')
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    debug_kdj_step_by_step()