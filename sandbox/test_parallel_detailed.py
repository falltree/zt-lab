import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import time
import polars as pl
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def worker_test(symbols):
    print(f"Worker: Received {len(symbols)} symbols")
    print(f"Worker: PID={os.getpid()}")
    
    try:
        print(f"Worker: Testing FactorEngine import...")
        from engines.factors.factor_engine import FactorEngine
        
        print(f"Worker: Testing calculator import...")
        from engines.factors.validated_factor_calculator import get_calculator
        
        print(f"Worker: Getting calculator...")
        calculator = get_calculator()
        print(f"Worker: Calculator loaded with {len(calculator._compute_functions)} groups")
        
        return True
    except Exception as e:
        print(f"Worker Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    symbols = ["000001", "000002"]
    
    print(f"Main: PID={os.getpid()}")
    print(f"Main: Pre-loading modules...")
    
    from engines.factors.factor_engine import FactorEngine
    from engines.factors.validated_factor_calculator import get_calculator
    
    print(f"Main: Testing calculator in main...")
    calculator = get_calculator()
    print(f"Main: Calculator loaded with {len(calculator._compute_functions)} groups")
    
    print("\nMain: Testing fork-based ProcessPoolExecutor...")
    ctx = multiprocessing.get_context('fork')
    
    start_time = time.time()
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as executor:
        print("Main: Submitting task...")
        future = executor.submit(worker_test, symbols)
        print("Main: Waiting for result...")
        try:
            result = future.result(timeout=30)
            print(f"Main: Result: {result}")
        except TimeoutError:
            print("Main: Timeout waiting for worker!")
            result = False
        except Exception as e:
            print(f"Main: Error: {e}")
            result = False
    
    elapsed = time.time() - start_time
    print(f"Main: Test completed in {elapsed:.2f} seconds")
    
    if result:
        print("Main: Parallel test PASSED!")
    else:
        print("Main: Parallel test FAILED!")