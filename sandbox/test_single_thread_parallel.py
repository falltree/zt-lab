#!/usr/bin/env python3
"""
Parallel test with single-threaded workers
"""
import os
os.environ['POLARS_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import polars as pl
pl.set_thread_pool_size(1)

import time
import sys
from engines.factors.factor_engine import FactorEngine
from concurrent.futures import ProcessPoolExecutor, as_completed

def main():
    print("=" * 60)
    print("Parallel Test - Single Threaded Workers")
    print("=" * 60)
    
    # Get symbols
    all_symbols = FactorEngine._get_all_symbols("daily")
    test_symbols = all_symbols[:10]
    print(f"Testing with {len(test_symbols)} symbols")
    
    # Split into batches
    batch1 = test_symbols[:5]
    batch2 = test_symbols[5:]
    
    print("\nStarting parallel computation...")
    start = time.time()
    
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(FactorEngine._compute_factors_batch, batch1, "daily"),
            executor.submit(FactorEngine._compute_factors_batch, batch2, "daily")
        ]
        
        for i, future in enumerate(as_completed(futures), 1):
            elapsed = time.time() - start
            result = future.result()
            print(f"Batch {i} completed in {elapsed:.2f}s: {len(result)} rows")
            sys.stdout.flush()
    
    total = time.time() - start
    print(f"\nTotal time: {total:.2f}s")
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
