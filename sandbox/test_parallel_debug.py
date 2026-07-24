import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import polars as pl
from concurrent.futures import ProcessPoolExecutor

def test_worker(symbols):
    print(f"Worker received {len(symbols)} symbols")
    try:
        from engines.factors.validated_factor_calculator import get_calculator
        calculator = get_calculator()
        print(f"Calculator loaded successfully with {len(calculator._compute_functions)} factor groups")
        return True
    except Exception as e:
        print(f"Error in worker: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    symbols = ["000001", "000002"]
    
    print("Testing parallel execution...")
    with ProcessPoolExecutor(max_workers=1) as executor:
        future = executor.submit(test_worker, symbols)
        result = future.result()
        print(f"Result: {result}")
    
    print("Test completed.")