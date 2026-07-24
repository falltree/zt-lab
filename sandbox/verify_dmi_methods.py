#!/usr/bin/env python3
"""
对比两种DMI计算方式：
1. 当前方式：tdx_sum + tdx_ma
2. 通达信标准方式：SMA递推平滑

通达信DMI公式：
TR := SMA(MAX(MAX(HIGH-LOW,ABS(HIGH-REF(CLOSE,1))),ABS(LOW-REF(CLOSE,1))),N,1);
HD := HIGH-REF(HIGH,1);
LD := REF(LOW,1)-LOW;
DMP:= SMA(IF(HD>0 AND HD>LD,HD,0),N,1);
DMM:= SMA(IF(LD>0 AND LD>HD,LD,0),N,1);
PDI: DMP*100/TR;
MDI: DMM*100/TR;
ADX: MA(ABS(MDI-PDI)/(MDI+PDI)*100,M);

SMA(X,N,M) = (X*M + Y*(N-M)) / N  其中Y是上一周期的SMA值
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.tdx import tdx_ref


def tdx_sma(arr, n, m):
    """通达信SMA递推函数: SMA(X, N, M) = (X*M + prev*(N-M)) / N"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        if i == 0 or np.isnan(result[i-1]):
            # 第一个有效值：直接用 X*M/N
            result[i] = arr[i] * m / n
        else:
            result[i] = (arr[i] * m + result[i-1] * (n - m)) / n
    return result


def compute_dmi_sma(high, low, close, n=14, m=6):
    """通达信标准DMI计算 - 使用SMA递推"""
    length = len(close)
    
    ref_close = tdx_ref(close, 1)
    ref_high = tdx_ref(high, 1)
    ref_low = tdx_ref(low, 1)
    
    # TR
    tr_arr = np.zeros(length)
    tr_arr[:] = np.nan
    for i in range(1, length):
        if np.isnan(ref_close[i]):
            continue
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - ref_close[i]), abs(low[i] - ref_close[i])))
    
    # HD, LD
    hd_arr = np.zeros(length)
    hd_arr[:] = np.nan
    ld_arr = np.zeros(length)
    ld_arr[:] = np.nan
    for i in range(1, length):
        if np.isnan(ref_high[i]) or np.isnan(ref_low[i]):
            continue
        hd_arr[i] = high[i] - ref_high[i]
        ld_arr[i] = ref_low[i] - low[i]
    
    # DM+, DM-
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_plus = np.where(np.isnan(hd_arr), 0.0, dm_plus)  # NaN位置设为0
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dm_minus = np.where(np.isnan(ld_arr), 0.0, dm_minus)
    
    # SMA平滑
    tr_sma = tdx_sma(tr_arr, n, 1)
    dmp_sma = tdx_sma(dm_plus, n, 1)
    dmm_sma = tdx_sma(dm_minus, n, 1)
    
    # PDI, MDI
    pdi = np.where((~np.isnan(tr_sma)) & (tr_sma != 0), dmp_sma / tr_sma * 100, np.nan)
    mdi = np.where((~np.isnan(tr_sma)) & (tr_sma != 0), dmm_sma / tr_sma * 100, np.nan)
    
    # DX
    dx_arr = np.where((~np.isnan(pdi)) & (~np.isnan(mdi)) & ((pdi + mdi) != 0),
                      np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    
    # ADX = MA(DX, M)
    from core.tdx import tdx_ma
    adx = tdx_ma(dx_arr, m)
    
    return pdi, mdi, adx, dx_arr


def compute_dmi_sum(high, low, close, n=14, m=6):
    """当前方式：tdx_sum + tdx_ma"""
    from core.tdx import tdx_sum, tdx_ma
    
    length = len(close)
    
    ref_close = tdx_ref(close, 1)
    ref_high = tdx_ref(high, 1)
    ref_low = tdx_ref(low, 1)
    
    tr_arr = np.zeros(length)
    tr_arr[:] = np.nan
    hd_arr = np.zeros(length)
    hd_arr[:] = np.nan
    ld_arr = np.zeros(length)
    ld_arr[:] = np.nan
    
    for i in range(1, length):
        if np.isnan(ref_close[i]):
            continue
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - ref_close[i]), abs(low[i] - ref_close[i])))
        hd_arr[i] = high[i] - ref_high[i]
        ld_arr[i] = ref_low[i] - low[i]
    
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    
    tr_sum = tdx_sum(tr_arr, n)
    dmp_sum = tdx_sum(dm_plus, n)
    dmm_sum = tdx_sum(dm_minus, n)
    
    pdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmp_sum / tr_sum * 100, np.nan)
    mdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmm_sum / tr_sum * 100, np.nan)
    
    dx_arr = np.where((~np.isnan(pdi)) & (~np.isnan(mdi)) & ((pdi + mdi) != 0),
                      np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    
    adx = tdx_ma(dx_arr, m)
    
    return pdi, mdi, adx, dx_arr


def main():
    print("=" * 80)
    print("对比DMI计算方式 - 000637 daily")
    print("=" * 80)
    
    symbol = "000637"
    raw_path = PathGuard.get_raw_path("daily")
    
    raw_parts = []
    for year_dir in sorted(raw_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p = month_dir / "data.parquet"
            if not p.exists():
                continue
            part = pl.scan_parquet(p)
            part = part.filter(pl.col("symbol") == symbol)
            part = part.collect()
            if len(part) > 0:
                raw_parts.append(part)
    
    raw_df = pl.concat(raw_parts, rechunk=True)
    raw_df = raw_df.sort("date")
    
    high = raw_df['high'].to_numpy()
    low = raw_df['low'].to_numpy()
    close = raw_df['close'].to_numpy()
    
    # 方式1：当前 tdx_sum
    pdi1, mdi1, adx1, dx1 = compute_dmi_sum(high, low, close)
    
    # 方式2：通达信标准 SMA递推
    pdi2, mdi2, adx2, dx2 = compute_dmi_sma(high, low, close)
    
    # 对比最后10个值
    print(f"\n{'日期':<14} {'PDI(sum)':>10} {'PDI(sma)':>10} {'MDI(sum)':>10} {'MDI(sma)':>10} {'DX(sum)':>10} {'DX(sma)':>10} {'ADX(sum)':>10} {'ADX(sma)':>10}")
    print("-" * 120)
    for i in range(-10, 0):
        d = str(raw_df['date'][i])
        print(f"{d:<14} {pdi1[i]:>10.2f} {pdi2[i]:>10.2f} {mdi1[i]:>10.2f} {mdi2[i]:>10.2f} {dx1[i]:>10.2f} {dx2[i]:>10.2f} {adx1[i]:>10.2f} {adx2[i]:>10.2f}")
    
    print(f"\n通达信正确值: ADX = 39.41")
    print(f"tdx_sum方式: ADX = {adx1[-1]:.2f}")
    print(f"SMA递推方式: ADX = {adx2[-1]:.2f}")
    
    # 检查min60
    print("\n" + "=" * 80)
    print("对比DMI计算方式 - 000711 min60")
    print("=" * 80)
    
    symbol = "000711"
    raw_path = PathGuard.get_raw_path("min60")
    
    raw_parts = []
    for year_dir in sorted(raw_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p = month_dir / "data.parquet"
            if not p.exists():
                continue
            part = pl.scan_parquet(p)
            part = part.filter(pl.col("symbol") == symbol)
            part = part.collect()
            if len(part) > 0:
                raw_parts.append(part)
    
    raw_df = pl.concat(raw_parts, rechunk=True)
    raw_df = raw_df.sort("datetime")
    
    high = raw_df['high'].to_numpy()
    low = raw_df['low'].to_numpy()
    close = raw_df['close'].to_numpy()
    
    pdi1, mdi1, adx1, dx1 = compute_dmi_sum(high, low, close)
    pdi2, mdi2, adx2, dx2 = compute_dmi_sma(high, low, close)
    
    # 20260522的数据
    from datetime import date
    target = date(2026, 5, 22)
    mask = raw_df['datetime'].dt.date() == target
    indices = np.where(mask.to_numpy())[0]
    
    correct = {
        "10:30": {"adx": 72.73, "zl12": 168964.81, "rsi3": 43.96},
        "11:30": {"adx": 69.94, "zl12": 171188.47, "rsi3": 47.22},
        "14:00": {"adx": 67.92, "zl12": 180201.81, "rsi3": 50.71},
        "15:00": {"adx": 65.9, "zl12": 185054.63, "rsi3": 50.71},
    }
    
    print(f"\n{'时间':<8} {'ADX(sum)':>10} {'ADX(sma)':>10} {'ADX正确':>10} {'sum对?':>6} {'sma对?':>6}")
    print("-" * 60)
    for idx in indices:
        t = str(raw_df['datetime'][idx])[11:16]
        if t in correct:
            c = correct[t]["adx"]
            ok1 = "✅" if abs(float(adx1[idx]) - c) < 0.1 else "❌"
            ok2 = "✅" if abs(float(adx2[idx]) - c) < 0.1 else "❌"
            print(f"{t:<8} {adx1[idx]:>10.2f} {adx2[idx]:>10.2f} {c:>10.2f} {ok1:>6} {ok2:>6}")


if __name__ == "__main__":
    main()
