import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
from engines.factors_46 import _ema_tdx, _sma_tdx
from engines.symbol_map_manager import SymbolMapManager

def debug_ma_calculation():
    config = load_config()
    raw_engine = RawEngine(config)
    symbol_manager = SymbolMapManager(config)

    raw_data = raw_engine.load_all_stocks(restore_symbols=True)
    if not raw_data:
        print("No data found")
        return

    # 获取第一只股票
    first_stock_code = list(raw_data.keys())[0]
    df = raw_data[first_stock_code].copy()
    df = df.sort_values('date').reset_index(drop=True)

    close_arr = df['close'].to_numpy()

    print(f"股票代码: {first_stock_code}")
    print(f"最近5天收盘价: {close_arr[-5:]}")

    # 测试不同的MA计算方法
    print("\n" + "=" * 80)
    print("对比不同MA计算方法")
    print("=" * 80)

    # 我们的EMA实现
    ma5_ema = _ema_tdx(close_arr, 5)
    ma10_ema = _ema_tdx(close_arr, 10)

    # 正确的SMA实现（手工验证）
    def simple_ma(arr, n):
        result = np.zeros(len(arr))
        result[:] = np.nan
        for i in range(n - 1, len(arr)):
            window = arr[i - n + 1:i + 1]
            if len(window) == n:
                result[i] = np.mean(window)
        return result

    ma5_sma = simple_ma(close_arr, 5)
    ma10_sma = simple_ma(close_arr, 10)

    # 验证SMA的正确性
    print("\n最近5天的MA5对比:")
    print("日期         收盘价       EMA-MA5      SMA-MA5")
    for i in range(-5, 0):
        print(f"第{i}天: {close_arr[i]:10.4f}  {ma5_ema[i]:10.4f}  {ma5_sma[i]:10.4f}")

    print("\n最后一天的MA5详细计算验证:")
    print(f"最近5个收盘价: {close_arr[-5:]}")
    print(f"SMA计算: {np.mean(close_arr[-5:])}")
    print(f"我们的EMA结果: {ma5_ema[-1]}")

    # 测试不同窗口的SMA
    for window in [5, 10, 20, 30, 60, 135]:
        if len(close_arr) >= window:
            our_ema = _ema_tdx(close_arr, window)[-1]
            correct_sma = simple_ma(close_arr, window)[-1]
            print(f"\nMA{window}:")
            print(f"  我们的EMA: {our_ema:.6f}")
            print(f"  正确的SMA: {correct_sma:.6f}")
            print(f"  差异: {abs(our_ema - correct_sma):.6f}")

    return df

debug_ma_calculation()