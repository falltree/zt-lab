#!/usr/bin/env python3
"""
测试通达信DMI的多种计算方式
方式1: SUM平滑TR/DM, MA平滑ADX (当前方式)
方式2: SMA平滑TR/DM, MA平滑ADX
方式3: SUM平滑TR/DM, SMA平滑ADX
方式4: Wilder平滑TR/DM, MA平滑ADX
方式5: 通达信标准 - SMA平滑TR/DM, SMA平滑ADX (但ADX的M参数不同)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from core.tdx import tdx_sum, tdx_ma


def sma_tdx(arr, n, m):
    """通达信SMA递推"""
    result = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        if i == 0 or np.isnan(result[i-1]):
            result[i] = arr[i]
        else:
            result[i] = (arr[i] * m + result[i-1] * (n - m)) / n
    return result


def ma_tdx(arr, n):
    """简单MA"""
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


def read_tdx_daily(filepath):
    with open(filepath, 'rb') as f:
        content = f.read()
    text = content.decode('gbk')
    lines = text.strip().split('\n')
    data_lines = lines[2:]
    
    dates, highs, lows, closes = [], [], [], []
    for line in data_lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) < 7:
            continue
        dates.append(parts[0])
        highs.append(float(parts[2]))
        lows.append(float(parts[3]))
        closes.append(float(parts[4]))
    
    return np.array(dates), np.array(highs), np.array(lows), np.array(closes)


def compute_tr_dm(high, low, close):
    """计算TR, HD, LD"""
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
    
    return tr_arr, dm_plus, dm_minus


def main():
    tdx_file = Path("/home/falltree/tdxraw/daily/SZ#000637.txt")
    dates, high, low, close = read_tdx_daily(tdx_file)
    tr_arr, dm_plus, dm_minus = compute_tr_dm(high, low, close)
    
    n = 14
    m = 6
    
    # 方式1: SUM + MA (当前)
    tr_s = tdx_sum(np.where(np.isnan(tr_arr), 0, tr_arr), n)
    dmp_s = tdx_sum(np.where(np.isnan(dm_plus), 0, dm_plus), n)
    dmm_s = tdx_sum(np.where(np.isnan(dm_minus), 0, dm_minus), n)
    pdi1 = np.where(tr_s != 0, dmp_s / tr_s * 100, np.nan)
    mdi1 = np.where(tr_s != 0, dmm_s / tr_s * 100, np.nan)
    dx1 = np.where((pdi1 + mdi1) != 0, np.abs(pdi1 - mdi1) / (pdi1 + mdi1) * 100, np.nan)
    adx1 = tdx_ma(dx1, m)
    
    # 方式2: SMA + MA
    tr_sm = sma_tdx(tr_arr, n, 1)
    dmp_sm = sma_tdx(dm_plus, n, 1)
    dmm_sm = sma_tdx(dm_minus, n, 1)
    pdi2 = np.where((~np.isnan(tr_sm)) & (tr_sm != 0), dmp_sm / tr_sm * 100, np.nan)
    mdi2 = np.where((~np.isnan(tr_sm)) & (tr_sm != 0), dmm_sm / tr_sm * 100, np.nan)
    dx2 = np.where((~np.isnan(pdi2)) & (~np.isnan(mdi2)) & ((pdi2 + mdi2) != 0),
                   np.abs(pdi2 - mdi2) / (pdi2 + mdi2) * 100, np.nan)
    adx2 = ma_tdx(dx2, m)
    
    # 方式3: SUM + SMA(ADX)
    adx3 = sma_tdx(dx1, m, 1)
    
    # 方式4: SMA + SMA(ADX)
    adx4 = sma_tdx(dx2, m, 1)
    
    # 方式5: SUM + SMA(ADX, N=14, M=1) - Wilder风格
    adx5 = sma_tdx(dx1, n, 1)
    
    # 方式6: SMA + SMA(ADX, N=14, M=1)
    adx6 = sma_tdx(dx2, n, 1)
    
    print(f"通达信正确值: ADX = 39.41\n")
    print(f"{'日期':<12} {'SUM+MA':>10} {'SMA+MA':>10} {'SUM+SMA6':>10} {'SMA+SMA6':>10} {'SUM+SMA14':>10} {'SMA+SMA14':>10}")
    print("-" * 90)
    for i in range(-10, 0):
        d = dates[i]
        vals = []
        for adx in [adx1, adx2, adx3, adx4, adx5, adx6]:
            v = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
            vals.append(v)
        print(f"{d:<12} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10} {vals[3]:>10} {vals[4]:>10} {vals[5]:>10}")
    
    # 也试试 MA(DX, M) 但DX用不同的PDI/MDI
    # 通达信标准公式中 ADX = MA(DX, M)  M=6
    # 但可能通达信内部用的是不同的参数
    
    # 方式7: 尝试ADX = MA(DX, N) N=14
    adx7 = ma_tdx(dx1, n)
    adx8 = ma_tdx(dx2, n)
    
    print(f"\n额外对比 (ADX = MA(DX, 14)):")
    print(f"{'日期':<12} {'SUM+MA14':>10} {'SMA+MA14':>10}")
    print("-" * 40)
    for i in range(-10, 0):
        d = dates[i]
        v7 = f"{adx7[i]:.2f}" if not np.isnan(adx7[i]) else "NaN"
        v8 = f"{adx8[i]:.2f}" if not np.isnan(adx8[i]) else "NaN"
        print(f"{d:<12} {v7:>10} {v8:>10}")


if __name__ == "__main__":
    main()
