import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import time

if __name__ == "__main__":
    print(f"Starting parallel rebuild at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    from engines.factors.factor_engine import FactorEngine
    from engines.factors.validated_factor_calculator import get_calculator
    
    print("Pre-loading factor calculator...")
    calculator = get_calculator()
    print(f"Loaded {len(calculator._compute_functions)} factor groups")
    
    print("\nStarting factor rebuild with parallel=True...")
    start_time = time.time()
    
    success = FactorEngine.rebuild_daily(parallel=True)
    
    elapsed = time.time() - start_time
    print(f"\nRebuild completed in {elapsed:.2f} seconds")
    print(f"Success: {success}")