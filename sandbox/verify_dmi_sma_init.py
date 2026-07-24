#!/usr/bin/env python3
"""
严格模拟通达信SMA函数
通达信SMA(X,N,M):
  Y = (X*M + Y'*(N-M)) / N
  初始值: Y[0] = X[0]  (不是X/N!)
  
关键区别：
  - 大智慧SMA: 第一个值 = X*M/N
  - 通达信SMA: 第一个值 = X (直接取值)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np


def sma_tdx_v2(arr, n, m):
    """通达信SMA函数 - 初始值=X[0]"""
    result = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        if i == 0:
            result[i] = arr[i]  # 通达信：第一个值直接取X
        elif np.isnan(result[i-1]):
            result[i] = arr[i]  # 前一个无效，也直接取X
        else:
            result[i] = (arr[i] * m + result[i-1] * (n - m)) / n
    return result


def sma_tdx_v1(arr, n, m):
    """通达信SMA函数 - 初始值=X*M/N"""
    result = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        if i == 0 or np.isnan(result[i-1]):
            result[i] = arr[i] * m / n
        else:
            result[i] = (arr[i] * m + result[i-1] * (n - m)) / n
    return result


def ma_tdx(arr, n):
    """通达信MA函数"""
    result = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        count = 0
        s = 0.0
        for j in range(max(0, i - n + 1), i + 1):
            if not np.isnan(arr[j]):
                s += arr[j]
                count += 1
        if count == n:
            result[i] = s / n
    return result


def read_tdx_daily(filepath, n_lines=None):
    with open(filepath, 'rb') as f:
        content = f.read()
    text = content.decode('gbk')
    lines = text.strip().split('\n')
    data_lines = lines[2:]
    if n_lines:
        data_lines = data_lines[-n_lines:]
    
    dates, opens, highs, lows, closes = [], [], [], [], []
    for line in data_lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) < 7:
            continue
        dates.append(parts[0])
        opens.append(float(parts[1]))
        highs.append(float(parts[2]))
        lows.append(float(parts[3]))
        closes.append(float(parts[4]))
    
    return {
        'date': np.array(dates),
        'open': np.array(opens),
        'high': np.array(highs),
        'low': np.array(lows),
        'close': np.array(closes),
    }


def compute_dmi(high, low, close, n=14, m=6, sma_func=sma_tdx_v2):
    """DMI计算"""
    length = len(close)
    
    tr_arr = np.full(length, np.nan)
    hd_arr = np.full(length, np.nan)
    ld_arr = np.full(length, np.nan)
    
    for i in range(1, length):
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - close[i-1]), abs(low[i] - close[i-1])))
        hd_arr[i] = high[i] - high[i-1]
        ld_arr[i] = low[i-1] - low[i]
    
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_plus = np.where(np.isnan(hd_arr), np.nan, dm_plus)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dm_minus = np.where(np.isnan(ld_arr), np.nan, dm_minus)
    
    tr_sma = sma_func(tr_arr, n, 1)
    dmp_sma = sma_func(dm_plus, n, 1)
    dmm_sma = sma_func(dm_minus, n, 1)
    
    pdi = np.where((~np.isnan(tr_sma)) & (tr_sma != 0), dmp_sma / tr_sma * 100, np.nan)
    mdi = np.where((~np.isnan(tr_sma)) & (tr_sma != 0), dmm_sma / tr_sma * 100, np.nan)
    
    dx_arr = np.where((~np.isnan(pdi)) & (~np.isnan(mdi)) & ((pdi + mdi) != 0),
                      np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    
    adx = ma_tdx(dx_arr, m)
    
    return pdi, mdi, adx, dx_arr


def main():
    tdx_file = Path("/home/falltree/tdxraw/daily/SZ#000637.txt")
    data = read_tdx_daily(tdx_file)
    
    high = data['high']
    low = data['low']
    close = data['close']
    
    # 方式1: SMA初始值=X[0]
    pdi1, mdi1, adx1, dx1 = compute_dmi(high, low, close, sma_func=sma_tdx_v2)
    
    # 方式2: SMA初始值=X*M/N
    pdi2, mdi2, adx2, dx2 = compute_dmi(high, low, close, sma_func=sma_tdx_v1)
    
    # 方式3: 当前系统 tdx_sum
    from core.tdx import tdx_sum, tdx_ma, tdx_ref
    length = len(close)
    tr_arr = np.full(length, np.nan)
    hd_arr = np.full(length, np.nan)
    ld_arr = np.full(length, np.nan)
    for i in range(1, length):
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - close[i-1]), abs(low[i] - close[i-1])))
        hd_arr[i] = high[i] - high[i-1]
        ld_arr[i] = low[i-1] - low[i]
    
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_plus = np.where(np.isnan(hd_arr), 0.0, dm_plus)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dm_minus = np.where(np.isnan(ld_arr), 0.0, dm_minus)
    
    tr_sum = tdx_sum(tr_arr, 14)
    dmp_sum = tdx_sum(dm_plus, 14)
    dmm_sum = tdx_sum(dm_minus, 14)
    
    pdi3 = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmp_sum / tr_sum * 100, np.nan)
    mdi3 = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmm_sum / tr_sum * 100, np.nan)
    dx3 = np.where((~np.isnan(pdi3)) & (~np.isnan(mdi3)) & ((pdi3 + mdi3) != 0),
                   np.abs(pdi3 - mdi3) / (pdi3 + mdi3) * 100, np.nan)
    adx3 = tdx_ma(dx3, 6)
    
    print("=" * 100)
    print(f"{'日期':<12} {'ADX(v2)':>10} {'ADX(v1)':>10} {'ADX(sum)':>10} {'PDI(v2)':>10} {'PDI(sum)':>10} {'MDI(v2)':>10} {'MDI(sum)':>10}")
    print("-" * 100)
    for i in range(-10, 0):
        d = data['date'][i]
        a1 = f"{adx1[i]:.2f}" if not np.isnan(adx1[i]) else "NaN"
        a2 = f"{adx2[i]:.2f}" if not np.isnan(adx2[i]) else "NaN"
        a3 = f"{adx3[i]:.2f}" if not np.isnan(adx3[i]) else "NaN"
        p1 = f"{pdi1[i]:.2f}" if not np.isnan(pdi1[i]) else "NaN"
        p3 = f"{pdi3[i]:.2f}" if not np.isnan(pdi3[i]) else "NaN"
        m1 = f"{mdi1[i]:.2f}" if not np.isnan(mdi1[i]) else "NaN"
        m3 = f"{mdi3[i]:.2f}" if not np.isnan(mdi3[i]) else "NaN"
        print(f"{d:<12} {a1:>10} {a2:>10} {a3:>10} {p1:>10} {p3:>10} {m1:>10} {m3:>10}")
    
    print(f"\n通达信正确值: ADX = 39.41")
    print(f"SMA(v2,X[0]初始化): ADX = {adx1[-1]:.2f}")
    print(f"SMA(v1,X*M/N初始化): ADX = {adx2[-1]:.2f}")
    print(f"tdx_sum方式:          ADX = {adx3[-1]:.2f}")
    
    # 详细对比PDI/MDI
    print(f"\n--- 详细对比最后5天PDI/MDI ---")
    print(f"{'日期':<12} {'PDI(v2)':>10} {'PDI(sum)':>10} {'MDI(v2)':>10} {'MDI(sum)':>10} {'DX(v2)':>10} {'DX(sum)':>10}")
    for i in range(-5, 0):
        d = data['date'][i]
        p1 = f"{pdi1[i]:.4f}" if not np.isnan(pdi1[i]) else "NaN"
        p3 = f"{pdi3[i]:.4f}" if not np.isnan(pdi3[i]) else "NaN"
        m1 = f"{mdi1[i]:.4f}" if not np.isnan(mdi1[i]) else "NaN"
        m3 = f"{mdi3[i]:.4f}" if not np.isnan(mdi3[i]) else "NaN"
        x1 = f"{dx1[i]:.4f}" if not np.isnan(dx1[i]) else "NaN"
        x3 = f"{dx3[i]:.4f}" if not np.isnan(dx3[i]) else "NaN"
        print(f"{d:<12} {p1:>10} {p3:>10} {m1:>10} {m3:>10} {x1:>10} {x3:>10}")


if __name__ == "__main__":
    main()
