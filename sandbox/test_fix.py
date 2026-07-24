"""只测试修复后的核心函数 - 不编译其他Numba函数，极速运行"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from numba import njit


# 把我们修复后的核心函数直接写在这里
@njit(cache=True)
def _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr):
    """主力净流入"""
    n = len(close_arr)
    result = np.zeros(n)
    result[:] = 0.0
    for i in range(n):
        high_val = high_arr[i]
        low_val = low_arr[i]
        close_val = close_arr[i]
        open_val = open_arr[i]
        amount_val = amount_arr[i]
        if high_val == low_val:
            qj0 = amount_val / 4.0
        else:
            qj0 = amount_val / (high_val - low_val)
        jj = (high_val + low_val + close_val) / 3.0
        buy1 = qj0 * (min(open_val, close_val) - low_val)
        buy2 = qj0 * (jj - min(close_val, open_val))
        sell1 = qj0 * (max(close_val, open_val) - jj)
        sell2 = qj0 * (high_val - max(open_val, close_val))
        result[i] = ((buy1 + buy2) - (sell1 + sell2)) / 10000.0
    return result


@njit(cache=True)
def _sum_tdx(arr, n):
    """求和 - 修复后的窗口索引"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(n - 1, len(arr)):
        sum_val = 0.0
        count = 0
        for j in range(n):
            val = arr[i - n + 1 + j]
            if not np.isnan(val):
                sum_val += val
                count += 1
        if count == n:
            result[i] = sum_val
    return result


def main():
    print("=" * 100)
    print("只测试修复后的核心函数（zl12和sum_tdx）")
    print("=" * 100)
    
    # 加载数据
    print("\n加载600000数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol") == "600000").collect()
    df = df.sort(["symbol", "date"])
    
    # 提取numpy数组
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    open_arr = df['open'].to_numpy()
    amount_arr = df['amount'].to_numpy()
    
    # 计算dt和zl12
    print("\n计算主力筹码...")
    dt = _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr)
    zl12 = _sum_tdx(dt, 250)
    
    # 找目标日期
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    
    # 找位置
    idx = None
    for i in range(len(df)):
        if df['date'][i] == target_date:
            idx = i
            break
    
    if idx is not None:
        print(f"\n" + "=" * 100)
        print(f"600000 @ 2025-01-02")
        print(f"=" * 100)
        print(f"Close: {df['close'][idx]:.4f}")
        print(f"\n修复后的zl12: {zl12[idx]:.4f}")
        print("=" * 100)
    
    print("\n完成！")


if __name__ == "__main__":
    main()
