"""
快速测试新的因子调试引擎
验证无 numba 依赖，单股票单因子快速计算
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import time
import polars as pl

from engines.factor.factor_debug_engine import FactorDebugEngine, debug_factor


def test_debug_engine():
    """测试调试引擎"""
    print("=" * 60)
    print("Testing Factor Debug Engine")
    print("=" * 60)
    
    fd = FactorDebugEngine()
    
    print("\n1. Testing RSI calculation...")
    t0 = time.time()
    df = fd.run("600519", ["rsi"], "2024-01-01", "2024-01-31")
    t1 = time.time()
    print(f"   Time: {t1 - t0:.2f}s")
    print(f"   Rows: {len(df)}")
    print(f"   Columns: {df.columns}")
    print(f"   Sample RSI values:")
    print(df.select(["date", "close", "delta", "gain", "loss", "rsi1", "rsi2"]).tail(5))
    
    print("\n2. Testing MACD calculation...")
    t0 = time.time()
    df = fd.run("600519", ["macd"], "2024-01-01", "2024-01-31")
    t1 = time.time()
    print(f"   Time: {t1 - t0:.2f}s")
    print(f"   Sample MACD values:")
    print(df.select(["date", "close", "dif", "dea", "macd"]).tail(5))
    
    print("\n3. Testing KDJ calculation...")
    t0 = time.time()
    df = fd.run("600519", ["kdj"], "2024-01-01", "2024-01-31")
    t1 = time.time()
    print(f"   Time: {t1 - t0:.2f}s")
    print(f"   Sample KDJ values:")
    print(df.select(["date", "close", "rsv", "k", "d", "j"]).tail(5))
    
    print("\n4. Testing ZLCC calculation...")
    t0 = time.time()
    df = fd.run("600519", ["zlcc"], "2024-01-01", "2024-01-31")
    t1 = time.time()
    print(f"   Time: {t1 - t0:.2f}s")
    print(f"   Sample ZLCC values:")
    print(df.select(["date", "close", "dt", "zl1", "zl12"]).tail(5))
    
    print("\n5. Testing multiple factors...")
    t0 = time.time()
    df = fd.run("600519", ["rsi", "macd", "kdj"], "2024-01-01", "2024-01-15")
    t1 = time.time()
    print(f"   Time: {t1 - t0:.2f}s")
    print(f"   Columns: {[c for c in df.columns if c not in ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']]}")
    
    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


def test_debug_engine_compare():
    """测试调试引擎的对比功能"""
    print("\n" + "=" * 60)
    print("Testing Factor Comparison")
    print("=" * 60)
    
    fd = FactorDebugEngine()
    
    print("\nComparing RSI calculation steps:")
    fd.compare("600519", "rsi", "2024-01-01", "2024-01-10")
    
    print("\nComparing MACD calculation steps:")
    fd.compare("600519", "macd", "2024-01-01", "2024-01-10")


if __name__ == "__main__":
    test_debug_engine()
    test_debug_engine_compare()
