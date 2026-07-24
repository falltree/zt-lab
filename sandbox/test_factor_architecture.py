#!/usr/bin/env python3
"""
Test the new factor architecture
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime, timedelta

print("Testing Factor Architecture...")
print("=" * 80)

# Test 1: Registry
print("\n[1/4] Testing Registry...")
from engines.factors.registry.factor_registry import get_registry, load_validated_factor_groups, get_all_validated_factors

registry = get_registry()
print(f"✓ Registry created")
print(f"  - Factor groups: {len(registry.factor_groups)}")

validated_groups = load_validated_factor_groups()
print(f"  - Validated groups: {[g.name for g in validated_groups]}")

all_factors = get_all_validated_factors()
print(f"  - Total factors: {len(all_factors)}")
print(f"  - Factors: {all_factors}")

# Test 2: Calculator
print("\n[2/4] Testing Calculator...")
from engines.factors.validated_factor_calculator import get_calculator

calc = get_calculator()
print(f"✓ Calculator created")
print(f"  - Compute functions loaded: {len(calc._compute_functions)}")

# Create simple test data
print("\n[3/4] Creating test data...")
n = 30
symbols = ['TEST001', 'TEST002']
base_date = datetime(2024, 1, 1)
dates = [base_date + timedelta(days=i) for i in range(n)]

data = []
for symbol in symbols:
    base = 100.0
    close = [base]
    for i in range(1, n):
        close.append(close[-1] + np.random.randn() * 2)
    
    for i in range(n):
        c = close[i]
        data.append({
            'symbol': symbol,
            'date': dates[i],
            'open': c - 0.5,
            'high': c + 1.0,
            'low': c - 1.0,
            'close': c,
            'volume': 1000000,
            'amount': c * 1000000
        })

df = pl.DataFrame(data)
print(f"✓ Test data created: {df.shape}")
print(f"  - Columns: {df.columns}")

# Test factor calculation
print("\n[4/4] Testing factor calculation...")
try:
    result = calc.compute_all_factors(df)
    print(f"✓ Factors calculated successfully!")
    print(f"  - Result shape: {result.shape}")
    
    factor_cols = [c for c in result.columns if c in all_factors]
    print(f"  - Factor columns found: {len(factor_cols)}")
    print(f"  - Factors: {factor_cols}")
    
    print("\n" + "=" * 80)
    print("✅ ALL TESTS PASSED!")
    print("=" * 80)
    sys.exit(0)
    
except Exception as e:
    print(f"❌ Error calculating factors: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
