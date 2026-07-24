import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import time
from engines.factors.factor_engine import FactorEngine
from engines.factors.validated_factor_calculator import get_calculator

def run_test():
    print(f"Starting minimal parallel test at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("Pre-loading factor calculator...")
    calculator = get_calculator()
    print(f"Loaded {len(calculator._compute_functions)} factor groups")
    
    # 只获取前2个股票来测试
    test_symbols = ["000001", "000002"]
    print(f"Testing with {len(test_symbols)} symbols: {test_symbols}")
    
    print("\nStarting parallel computation with 2 workers...")
    start_time = time.time()
    
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    
    ctx = multiprocessing.get_context('fork')
    
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as executor:
        future1 = executor.submit(FactorEngine._compute_factors_batch, ["000001"], "daily")
        future2 = executor.submit(FactorEngine._compute_factors_batch, ["000002"], "daily")
        
        try:
            df1 = future1.result(timeout=60)
            print(f"Symbol 000001 completed: {len(df1)} records")
            
            df2 = future2.result(timeout=60)
            print(f"Symbol 000002 completed: {len(df2)} records")
            
        except TimeoutError:
            print("Timeout!")
        except Exception as e:
            print(f"Error: {e}")
    
    elapsed = time.time() - start_time
    print(f"\nTest completed in {elapsed:.2f} seconds")

if __name__ == "__main__":
    run_test()