#!/usr/bin/env python3
"""
直接从通达信源数据手动计算DMI
严格按照通达信公式：
TR := SMA(MAX(MAX(HIGH-LOW,ABS(HIGH-REF(CLOSE,1))),ABS(LOW-REF(CLOSE,1))),N,1);
DMP:= SMA(IF(HD>0 AND HD>LD,HD,0),N,1);
DMM:= SMA(IF(LD>0 AND LD>HD,LD,0),N,1);
PDI: DMP*100/TR;
MDI: DMM*100/TR;
ADX: MA(ABS(MDI-PDI)/(MDI+PDI)*100,M);

SMA(X,N,M)定义：
  Y = (X*M + Y'*(N-M))/N  其中Y'是上一周期的SMA值
  第一个值: Y = X/N (当M=1时)

MA(X,N)定义：
  简单滑动平均，窗口N
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np


def read_tdx_daily(filepath, n_lines=None):
    """读取通达信日线文件"""
    with open(filepath, 'rb') as f:
        content = f.read()
    text = content.decode('gbk')
    lines = text.strip().split('\n')
    
    # 跳过前2行（标题行）
    data_lines = lines[2:]
    if n_lines:
        data_lines = data_lines[-n_lines:]
    
    dates = []
    opens = []
    highs = []
    lows = []
    closes = []
    volumes = []
    amounts = []
    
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
        volumes.append(float(parts[5]))
        amounts.append(float(parts[6]))
    
    return {
        'date': np.array(dates),
        'open': np.array(opens),
        'high': np.array(highs),
        'low': np.array(lows),
        'close': np.array(closes),
        'volume': np.array(volumes),
        'amount': np.array(amounts),
    }


def sma_tdx(arr, n, m):
    """通达信SMA函数 - 严格递推"""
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
    """通达信MA函数 - 简单滑动平均"""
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


def compute_dmi_tdx(high, low, close, n=14, m=6):
    """通达信标准DMI计算"""
    length = len(close)
    
    # TR
    tr_arr = np.full(length, np.nan)
    for i in range(1, length):
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - close[i-1]), abs(low[i] - close[i-1])))
    
    # HD, LD
    hd_arr = np.full(length, np.nan)
    ld_arr = np.full(length, np.nan)
    for i in range(1, length):
        hd_arr[i] = high[i] - high[i-1]
        ld_arr[i] = low[i-1] - low[i]
    
    # DM+, DM-
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_plus = np.where(np.isnan(hd_arr), np.nan, dm_plus)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dm_minus = np.where(np.isnan(ld_arr), np.nan, dm_minus)
    
    # SMA平滑
    tr_sma = sma_tdx(tr_arr, n, 1)
    dmp_sma = sma_tdx(dm_plus, n, 1)
    dmm_sma = sma_tdx(dm_minus, n, 1)
    
    # PDI, MDI
    pdi = np.where((~np.isnan(tr_sma)) & (tr_sma != 0), dmp_sma / tr_sma * 100, np.nan)
    mdi = np.where((~np.isnan(tr_sma)) & (tr_sma != 0), dmm_sma / tr_sma * 100, np.nan)
    
    # DX
    dx_arr = np.where((~np.isnan(pdi)) & (~np.isnan(mdi)) & ((pdi + mdi) != 0),
                      np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    
    # ADX = MA(DX, M)
    adx = ma_tdx(dx_arr, m)
    
    return pdi, mdi, adx, dx_arr


def main():
    print("=" * 80)
    print("从通达信源数据直接计算DMI - 000637")
    print("=" * 80)
    
    tdx_file = Path("/home/falltree/tdxraw/daily/SZ#000637.txt")
    data = read_tdx_daily(tdx_file)
    
    high = data['high']
    low = data['low']
    close = data['close']
    
    print(f"数据行数: {len(close)}")
    print(f"最后5天日期: {data['date'][-5:]}")
    print(f"最后5天收盘: {close[-5:]}")
    
    pdi, mdi, adx, dx = compute_dmi_tdx(high, low, close)
    
    print(f"\n最后10天DMI值:")
    print(f"{'日期':<12} {'PDI':>8} {'MDI':>8} {'DX':>8} {'ADX':>8}")
    print("-" * 50)
    for i in range(-10, 0):
        d = data['date'][i]
        p = f"{pdi[i]:.2f}" if not np.isnan(pdi[i]) else "NaN"
        m = f"{mdi[i]:.2f}" if not np.isnan(mdi[i]) else "NaN"
        x = f"{dx[i]:.2f}" if not np.isnan(dx[i]) else "NaN"
        a = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
        print(f"{d:<12} {p:>8} {m:>8} {x:>8} {a:>8}")
    
    print(f"\n通达信正确值: ADX = 39.41")
    print(f"计算值: ADX = {adx[-1]:.2f}")
    print(f"差异: {abs(float(adx[-1]) - 39.41):.4f}")
    
    # 也试试Wilder平滑法
    print("\n\n" + "=" * 80)
    print("对比：Wilder平滑法（EMA递推）")
    print("=" * 80)
    
    # Wilder平滑: Y = Y' - Y'/N + X = Y' * (N-1)/N + X
    # 等价于 EMA with alpha = 1/N
    def wilder_smooth(arr, n):
        result = np.full(len(arr), np.nan)
        for i in range(len(arr)):
            if np.isnan(arr[i]):
                continue
            if i == 0 or np.isnan(result[i-1]):
                result[i] = arr[i]
            else:
                result[i] = result[i-1] * (n - 1) / n + arr[i]
        return result
    
    tr_ws = wilder_smooth(tr_arr if 'tr_arr' in dir() else np.zeros(1), n)  # 不用这个
    
    # 重新计算
    length = len(close)
    tr_arr = np.full(length, np.nan)
    for i in range(1, length):
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - close[i-1]), abs(low[i] - close[i-1])))
    
    hd_arr = np.full(length, np.nan)
    ld_arr = np.full(length, np.nan)
    for i in range(1, length):
        hd_arr[i] = high[i] - high[i-1]
        ld_arr[i] = low[i-1] - low[i]
    
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_plus = np.where(np.isnan(hd_arr), np.nan, dm_plus)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dm_minus = np.where(np.isnan(ld_arr), np.nan, dm_minus)
    
    tr_ws = wilder_smooth(tr_arr, n)
    dmp_ws = wilder_smooth(dm_plus, n)
    dmm_ws = wilder_smooth(dm_minus, n)
    
    pdi_ws = np.where((~np.isnan(tr_ws)) & (tr_ws != 0), dmp_ws / tr_ws * 100, np.nan)
    mdi_ws = np.where((~np.isnan(tr_ws)) & (tr_ws != 0), dmm_ws / tr_ws * 100, np.nan)
    
    dx_ws = np.where((~np.isnan(pdi_ws)) & (~np.isnan(mdi_ws)) & ((pdi_ws + mdi_ws) != 0),
                     np.abs(pdi_ws - mdi_ws) / (pdi_ws + mdi_ws) * 100, np.nan)
    
    adx_ws = ma_tdx(dx_ws, m)
    
    print(f"\n最后10天DMI值 (Wilder平滑):")
    print(f"{'日期':<12} {'PDI':>8} {'MDI':>8} {'DX':>8} {'ADX':>8}")
    print("-" * 50)
    for i in range(-10, 0):
        d = data['date'][i]
        p = f"{pdi_ws[i]:.2f}" if not np.isnan(pdi_ws[i]) else "NaN"
        m = f"{mdi_ws[i]:.2f}" if not np.isnan(mdi_ws[i]) else "NaN"
        x = f"{dx_ws[i]:.2f}" if not np.isnan(dx_ws[i]) else "NaN"
        a = f"{adx_ws[i]:.2f}" if not np.isnan(adx_ws[i]) else "NaN"
        print(f"{d:<12} {p:>8} {m:>8} {x:>8} {a:>8}")
    
    print(f"\n通达信正确值: ADX = 39.41")
    print(f"计算值 (Wilder): ADX = {adx_ws[-1]:.2f}")


if __name__ == "__main__":
    main()
