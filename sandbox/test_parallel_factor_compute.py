import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import time
import polars as pl
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def worker_compute(symbols):
    print(f"Worker {os.getpid()}: Computing factors for {len(symbols)} symbols")
    
    try:
        from engines.factors.factor_engine import FactorEngine
        
        df = FactorEngine._load_stock_data_for_symbols(symbols, "daily")
        print(f"Worker {os.getpid()}: Loaded {len(df)} rows")
        
        if len(df) == 0:
            print(f"Worker {os.getpid()}: No data")
            return pl.DataFrame()
        
        from engines.factors.validated_factor_calculator import get_calculator
        calculator = get_calculator()
        df_factors = calculator.compute_all_factors(df)
        
        print(f"Worker {os.getpid()}: Computed {len(df_factors)} factor rows")
        return df_factors
    
    except Exception as e:
        print(f"Worker {os.getpid()} Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return pl.DataFrame()

if __name__ == "__main__":
    symbols = ["000001", "000002", "000004", "000005"]
    
    print(f"Main: PID={os.getpid()}")
    print(f"Main: Pre-loading modules...")
    
    from engines.factors.factor_engine import FactorEngine
    from engines.factors.validated_factor_calculator import get_calculator
    
    print(f"Main: Testing calculator in main...")
    calculator = get_calculator()
    print(f"Main: Calculator loaded with {len(calculator._compute_functions)} groups")
    
    print("\nMain: Testing fork-based ProcessPoolExecutor with actual computation...")
    ctx = multiprocessing.get_context('fork')
    
    start_time = time.time()
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as executor:
        print("Main: Submitting tasks...")
        
        future1 = executor.submit(worker_compute, symbols[:2])
        future2 = executor.submit(worker_compute, symbols[2:])
        
        print("Main: Waiting for results...")
        try:
            result1 = future1.result(timeout=120)
            result2 = future2.result(timeout=120)
            
            print(f"Main: Result1 has {len(result1)} rows")
            print(f"Main: Result2 has {len(result2)} rows")
            
        except TimeoutError:
            print("Main: Timeout waiting for workers!")
        except Exception as e:
            print(f"Main: Error: {e}")
    
    elapsed = time.time() - start_time
    print(f"Main: Test completed in {elapsed:.2f} seconds")