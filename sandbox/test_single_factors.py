"""
测试单个因子函数
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
import numpy as np
from pathlib import Path

from engines.factors_46 import (
    compute_zlcc,
    compute_ma,
    compute_macd,
    compute_kdj,
    compute_rsi,
    compute_cci,
    compute_dmi,
)

def test_single_factors():
    """测试单个因子函数"""
    raw_path = Path("/home/falltree/zt-lab/storage/raw/daily")
    data_file = raw_path / "year=2024" / "month=01" / "data.parquet"

    df = pl.read_parquet(data_file)
    symbol = df["symbol"].unique()[0]
    stock = df.filter(pl.col("symbol") == symbol).sort("date")

    print(f"Testing with symbol: {symbol}")
    print(f"Rows: {len(stock)}")

    print("\n--- Testing compute_kdj ---")
    try:
        kdj_result = compute_kdj(stock)
        print(f"Success! Columns: {kdj_result.columns}")
        print(f"Last 3 rows of k,d,j:")
        for row in kdj_result.tail(3).iter_rows(named=True):
            print(f"  date={row.get('date')}, k={row.get('k')}, d={row.get('d')}, j={row.get('j')}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n--- Testing compute_dmi ---")
    try:
        dmi_result = compute_dmi(stock)
        print(f"Success! Columns: {dmi_result.columns}")
        print(f"Last 3 rows of pdi,mdi,adx:")
        for row in dmi_result.tail(3).iter_rows(named=True):
            print(f"  date={row.get('date')}, pdi={row.get('pdi')}, mdi={row.get('mdi')}, adx={row.get('adx')}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n--- Testing compute_cci ---")
    try:
        cci_result = compute_cci(stock)
        print(f"Success! Columns: {cci_result.columns}")
        print(f"Last 3 rows of cci:")
        for row in cci_result.tail(3).iter_rows(named=True):
            print(f"  date={row.get('date')}, cci={row.get('cci')}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n--- Testing compute_rsi ---")
    try:
        rsi_result = compute_rsi(stock)
        print(f"Success! Columns: {rsi_result.columns}")
        print(f"Last 3 rows of rsi1,rsi2,rsi3:")
        for row in rsi_result.tail(3).iter_rows(named=True):
            print(f"  date={row.get('date')}, rsi1={row.get('rsi1')}, rsi2={row.get('rsi2')}, rsi3={row.get('rsi3')}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_single_factors()
