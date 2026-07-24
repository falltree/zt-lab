"""超级简化 - 只验证关键因子！！！"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from numba import njit


# 直接把我们修复后的函数写在这儿！！！
@njit(cache=True)
def _sum_tdx(arr, n):
    """求和 - 修复版"""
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


@njit(cache=True)
def _ma_tdx(arr, n):
    """简单滑动平均"""
    out = np.empty(len(arr))
    out[:] = np.nan
    s = 0.0
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            s += arr[i]
            if i >= n and not np.isnan(arr[i - n]):
                s -= arr[i - n]
            if i >= n - 1:
                out[i] = s / n
    return out


@njit(cache=True)
def _ema_tdx(arr, n):
    """指数移动平均"""
    out = np.empty(len(arr))
    out[:] = np.nan
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    if first_valid == -1:
        return out
    out[first_valid] = arr[first_valid]
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            if not np.isnan(out[i-1]):
                out[i] = out[i-1]
        elif not np.isnan(out[i-1]):
            out[i] = (2 * arr[i] + (n - 1) * out[i-1]) / (n + 1)
    return out


@njit(cache=True, parallel=True)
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
def _dmi_tdx(high_arr, low_arr, close_arr, n, m=6):
    """DMI - 修复版"""
    len_arr = len(close_arr)
    pdi = np.zeros(len_arr)
    pdi[:] = np.nan
    mdi = np.zeros(len_arr)
    mdi[:] = np.nan
    adx = np.zeros(len_arr)
    adx[:] = np.nan
    tr_arr = np.zeros(len_arr)
    tr_arr[:] = np.nan
    hd_arr = np.zeros(len_arr)
    hd_arr[:] = np.nan
    ld_arr = np.zeros(len_arr)
    ld_arr[:] = np.nan
    for i in range(1, len_arr):
        ref_high = high_arr[i-1]
        ref_low = low_arr[i-1]
        ref_close = close_arr[i-1]
        if np.isnan(ref_high) or np.isnan(ref_low) or np.isnan(ref_close):
            continue
        tr1 = high_arr[i] - low_arr[i]
        tr2 = abs(high_arr[i] - ref_close)
        tr3 = abs(low_arr[i] - ref_close)
        tr_arr[i] = max(tr1, max(tr2, tr3))
        hd = high_arr[i] - ref_high
        ld = ref_low - low_arr[i]
        hd_arr[i] = hd
        ld_arr[i] = ld
    for i in range(n, len_arr):
        tr_sum = 0.0
        dm_plus_sum = 0.0
        dm_minus_sum = 0.0
        valid = True
        for j in range(n):
            idx = i - n + 1 + j
            if np.isnan(tr_arr[idx]) or np.isnan(hd_arr[idx]) or np.isnan(ld_arr[idx]):
                valid = False
                break
            tr_sum += tr_arr[idx]
            hd = hd_arr[idx]
            ld = ld_arr[idx]
            if hd > 0 and hd > ld:
                dm_plus_sum += hd
            if ld > 0 and ld > hd:
                dm_minus_sum += ld
        if not valid:
            continue
        if tr_sum == 0:
            pdi[i] = 0
            mdi[i] = 0
        else:
            pdi[i] = dm_plus_sum / tr_sum * 100
            mdi[i] = dm_minus_sum / tr_sum * 100
    for i in range(len_arr):
        if np.isnan(pdi[i]) or np.isnan(mdi[i]):
            continue
        if (pdi[i] + mdi[i]) == 0:
            continue
        adx[i] = abs(pdi[i] - mdi[i]) / (pdi[i] + mdi[i]) * 100
    adx = _ma_tdx(adx, m)
    return pdi, mdi, adx


def main():
    print("=" * 80)
    print("超级简化验证")
    print("=" * 80)
    
    # 加载600000的数据
    print("\n加载原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol") == "600000").collect()
    df = df.sort(["symbol", "date"])
    
    print(f"数据加载完成：{len(df)} 条")
    
    # 提取数据
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    open_arr = df['open'].to_numpy()
    amount_arr = df['amount'].to_numpy()
    
    # === 计算关键因子 ===
    print("\n计算...")
    
    # MA
    ma5 = _ma_tdx(close_arr, 5)
    ma10 = _ma_tdx(close_arr, 10)
    ma20 = _ma_tdx(close_arr, 20)
    ma60 = _ma_tdx(close_arr, 60)
    ma135 = _ma_tdx(close_arr, 135)
    
    # MACD
    ema12 = _ema_tdx(close_arr, 12)
    ema26 = _ema_tdx(close_arr, 26)
    dif = ema12 - ema26
    dea = _ema_tdx(dif, 9)
    macd = (dif - dea) * 2
    
    # DMI
    pdi, mdi, adx = _dmi_tdx(high_arr, low_arr, close_arr, 14, 6)
    
    # ZL12
    dt = _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr)
    zl12 = _sum_tdx(dt, 250)
    
    # 找2025-01-02
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    target_idx = None
    for i in range(len(df)):
        if df['date'][i] == target_date:
            target_idx = i
            break
    
    if target_idx is not None:
        print("\n" + "=" * 80)
        print("600000 @ 2025-01-02")
        print("=" * 80)
        print(f"Close: {df['close'][target_idx]:.4f}")
        print(f"\nMA 系列:")
        print(f"  MA5:  {ma5[target_idx]:.4f}")
        print(f"  MA10: {ma10[target_idx]:.4f}")
        print(f"  MA20: {ma20[target_idx]:.4f}")
        print(f"  MA60: {ma60[target_idx]:.4f}")
        print(f"  MA135:{ma135[target_idx]:.4f}")
        print(f"\nMACD:")
        print(f"  DIF:  {dif[target_idx]:.4f}")
        print(f"  DEA:  {dea[target_idx]:.4f}")
        print(f"  MACD: {macd[target_idx]:.4f}")
        print(f"\nDMI:")
        print(f"  ADX:  {adx[target_idx]:.4f}")
        print(f"\n主力筹码:")
        print(f"  ZL12: {zl12[target_idx]:.4f}")
        print("=" * 80)
    
    print("\n完成！")


if __name__ == "__main__":
    main()
