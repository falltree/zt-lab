"""快速验证关键因子的修复 - 只计算 zl12"""
import sys
from pathlib import Path

import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from numba import njit


# 把我们修复的函数直接写在这里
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
    """求和 - 修复后的版本，使用正确的窗口 i-n+1 到 i"""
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
    print("=" * 80)
    print("快速验证 zl12 的修复")
    print("=" * 80)
    
    # 加载数据
    print("\n加载 600000 的数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol") == "600000").collect()
    df = df.sort(["symbol", "date"])
    
    print(f"数据加载完成，共 {len(df)} 条记录")
    
    # 单独计算 zl12
    print("\n计算 zl12（主力净流入250日）...")
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    open_arr = df['open'].to_numpy()
    amount_arr = df['amount'].to_numpy()
    
    dt_arr = _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr)
    zl12_arr = _sum_tdx(dt_arr, 250)
    
    # 找到 2025-01-02 的行
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    df_target = df.filter(pl.col("date") == target_date)
    
    # 获取位置
    idx_target = None
    for i in range(len(df)):
        if df['date'][i] == df_target['date'][0]:
            idx_target = i
            break
    
    print(f"\n2025-01-02 的结果：")
    print(f"  Close:  {df_target['close'][0]:.4f}")
    print(f"  zl12:   {zl12_arr[idx_target]:.4f}")
    
    print(f"\n验证完成！")


if __name__ == "__main__":
    main()
