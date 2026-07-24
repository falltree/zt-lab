import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import time
from engines.factors.factor_engine import FactorEngine
from engines.factors.validated_factor_calculator import get_calculator

def run_test():
    print(f"Starting parallel debug test at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("Pre-loading factor calculator...")
    calculator = get_calculator()
    print(f"Loaded {len(calculator._compute_functions)} factor groups")
    
    # 只获取前10个股票来测试
    all_symbols = FactorEngine._get_all_symbols("daily")
    test_symbols = all_symbols[:10]
    print(f"Testing with {len(test_symbols)} symbols: {test_symbols}")
    
    # 使用不同的batch size测试
    for batch_size in [2, 5, 10]:
        print(f"\n=== Testing batch_size={batch_size} ===")
        
        batches = [test_symbols[i:i + batch_size] for i in range(0, len(test_symbols), batch_size)]
        print(f"Created {len(batches)} batches")
        
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        
        ctx = multiprocessing.get_context('fork')
        
        start_time = time.time()
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as executor:
            futures = {}
            for idx, batch in enumerate(batches):
                print(f"Submitting batch {idx+1}: {batch}")
                future = executor.submit(FactorEngine._compute_factors_batch, batch, "daily")
                futures[future] = (idx, batch)
            
            completed = 0
            for future in futures:
                idx, batch = futures[future]
                try:
                    print(f"Waiting for batch {idx+1}...")
                    df = future.result(timeout=120)
                    print(f"Batch {idx+1} completed: {len(df)} records")
                    completed += 1
                except TimeoutError:
                    print(f"Batch {idx+1} TIMEOUT!")
                except Exception as e:
                    print(f"Batch {idx+1} failed: {e}")
        
        elapsed = time.time() - start_time
        print(f"Test with batch_size={batch_size} completed in {elapsed:.2f} seconds, {completed}/{len(batches)} batches completed")

if __name__ == "__main__":
    run_test()