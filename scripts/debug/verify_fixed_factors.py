import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
from engines.factors_46 import FACTOR_LIST
from engines.symbol_map_manager import SymbolMapManager

def verify_fixed_factors():
    config = load_config()
    raw_engine = RawEngine(config)
    symbol_manager = SymbolMapManager(config)

    raw_data = raw_engine.load_all_stocks(restore_symbols=True)
    if not raw_data:
        print("No data found")
        return

    first_stock_code = list(raw_data.keys())[0]
    df = raw_data[first_stock_code].copy()
    df = df.sort_values('date').reset_index(drop=True)

    close_arr = df['close'].to_numpy()
    print(f"股票代码: {first_stock_code}")
    print(f"最近5天收盘价: {close_arr[-5:]}")
    print(f"MA5手工验证: {np.mean(close_arr[-5:])}")

    # 使用修复后的factors_46计算
    import polars as pl
    df['stock_code'] = first_stock_code
    df_polars = pl.from_pandas(df)

    from engines.factors_46 import compute_all_factors
    df_factors = compute_all_factors(df_polars).to_pandas()

    # 获取最后一天的因子值
    last_row = df_factors.iloc[-1]

    print(f"\n修复后的MA因子值 (最后一天):")
    print(f"  ma5:  {last_row['ma5']:.6f}")
    print(f"  ma10: {last_row['ma10']:.6f}")
    print(f"  ma20: {last_row['ma20']:.6f}")
    print(f"  ma30: {last_row['ma30']:.6f}")
    print(f"  ma60: {last_row['ma60']:.6f}")
    print(f"  ma135: {last_row['ma135']:.6f}")

    # 手工验证MA5
    print(f"\n手工验证MA5:")
    print(f"  最近5个收盘价: {close_arr[-5:]}")
    print(f"  计算结果: {np.mean(close_arr[-5:])}")
    print(f"  因子值: {last_row['ma5']}")
    print(f"  差异: {abs(np.mean(close_arr[-5:]) - last_row['ma5']):.6f}")

    # 显示所有46个因子
    print(f"\n全部46个因子值 (最后一天):")
    for i, factor in enumerate(FACTOR_LIST, 1):
        val = last_row.get(factor, None)
        if val is not None and not pd.isna(val):
            print(f"{i:2d}. {factor:15s}: {val:12.4f}")
        else:
            print(f"{i:2d}. {factor:15s}: {'NaN':>12}")

verify_fixed_factors()