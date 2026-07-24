#!/usr/bin/env python3
"""
Direct calculator test
"""
import time
import sys
import polars as pl
from engines.factors.validated_factor_calculator import get_calculator
from engines.factors.factor_engine import FactorEngine

def main():
    print("=" * 60)
    print("Direct Calculator Test")
    print("=" * 60)
    
    # Get symbols
    all_symbols = FactorEngine._get_all_symbols("daily")
    test_symbols = all_symbols[:5]
    print(f"Testing with {len(test_symbols)} symbols")
    
    # Load data
    print("\nLoading data...")
    df = FactorEngine._load_stock_data_for_symbols(test_symbols, "daily")
    print(f"Loaded {len(df)} rows")
    
    # Get calculator
    print("\nGetting calculator...")
    calculator = get_calculator()
    print(f"Loaded {len(calculator._compute_functions)} factor groups")
    
    # Compute factors
    print("\nComputing factors...")
    start = time.time()
    df_factors = calculator.compute_all_factors(df)
    elapsed = time.time() - start
    
    print(f"Completed in {elapsed:.2f}s")
    print(f"Result: {len(df_factors)} rows, {len(df_factors.columns)} columns")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
