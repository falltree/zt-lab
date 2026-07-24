import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import time
from engines.factors.factor_engine import FactorEngine
from engines.factors.validated_factor_calculator import get_calculator

# 临时修改batch大小
FactorEngine._N_WORKERS = 2
FactorEngine._STOCKS_PER_WORKER = 50

def run_test():
    print(f"Starting parallel rebuild with small batch at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("Pre-loading factor calculator...")
    calculator = get_calculator()
    print(f"Loaded {len(calculator._compute_functions)} factor groups")
    
    # 只获取前100个股票来测试
    all_symbols = FactorEngine._get_all_symbols("daily")
    test_symbols = all_symbols[:100]
    print(f"Testing with {len(test_symbols)} symbols")
    
    print("\nStarting parallel computation...")
    start_time = time.time()
    
    # 使用自定义的小批量并行处理
    batches = [test_symbols[i:i + 50] for i in range(0, len(test_symbols), 50)]
    
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    
    ctx = multiprocessing.get_context('fork')
    
    total_records = 0
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as executor:
        futures = {}
        for idx, batch in enumerate(batches):
            print(f"Submitting batch {idx+1}/{len(batches)} with {len(batch)} symbols")
            future = executor.submit(FactorEngine._compute_factors_batch, batch, "daily")
            futures[future] = idx
        
        for future in futures:
            idx = futures[future]
            try:
                df = future.result(timeout=120)
                print(f"Batch {idx+1} completed: {len(df)} records")
                total_records += len(df)
            except Exception as e:
                print(f"Batch {idx+1} failed: {e}")
    
    elapsed = time.time() - start_time
    print(f"\nTest completed in {elapsed:.2f} seconds")
    print(f"Total records: {total_records}")

if __name__ == "__main__":
    run_test()