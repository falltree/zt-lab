#!/usr/bin/env python3
"""
验证ZLCC因子 - amount单位问题
从raw parquet读取数据，对比用元和万元计算ZLCC
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.tdx import tdx_sum, tdx_ma


def compute_zlcc_single(high_arr, low_arr, close_arr, open_arr, amount_arr):
    """ZLCC计算"""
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
        min_oc = min(open_val, close_val)
        max_oc = max(open_val, close_val)
        
        buy1 = qj0 * (min_oc - low_val)
        buy2 = qj0 * (jj - min_oc)
        sell1 = qj0 * (max_oc - jj)
        sell2 = qj0 * (high_val - max_oc)
        
        result[i] = (buy1 + buy2) - (sell1 + sell2)
    
    return result


def main():
    print("=" * 80)
    print("验证ZLCC因子 - 000711 min60 - amount单位问题")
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
    
    if not raw_parts:
        print("❌ 无数据")
        return
    
    raw_df = pl.concat(raw_parts, rechunk=True)
    raw_df = raw_df.sort("datetime")
    
    high = raw_df['high'].to_numpy()
    low = raw_df['low'].to_numpy()
    close = raw_df['close'].to_numpy()
    open_ = raw_df['open'].to_numpy()
    amount_wan = raw_df['amount'].to_numpy()  # 万元
    
    print(f"数据行数: {len(close)}")
    print(f"amount单位: 万元")
    print(f"最后4行amount: {amount_wan[-4:]}")
    
    # 方式1: 用万元计算 (当前方式)
    dt_wan = compute_zlcc_single(high, low, close, open_, amount_wan)
    zl12_wan = tdx_sum(dt_wan, 250)
    
    # 方式2: 用元计算 (amount * 10000)
    amount_yuan = amount_wan * 10000
    dt_yuan = compute_zlcc_single(high, low, close, open_, amount_yuan)
    zl12_yuan = tdx_sum(dt_yuan, 250)
    
    # 通达信正确值
    correct = {
        "10:30": {"adx": 72.73, "zl12": 168964.81, "rsi3": 43.96},
        "11:30": {"adx": 69.94, "zl12": 171188.47, "rsi3": 47.22},
        "14:00": {"adx": 67.92, "zl12": 180201.81, "rsi3": 50.71},
        "15:00": {"adx": 65.9, "zl12": 185054.63, "rsi3": 50.71},
    }
    
    target = date(2026, 5, 22)
    mask = raw_df['datetime'].dt.date() == target
    indices = np.where(mask.to_numpy())[0]
    
    print(f"\n20260522 ZL12对比:")
    print(f"{'时间':<8} {'ZL12(万元)':>15} {'ZL12(元)':>15} {'正确值':>15} {'万元对?':>8} {'元对?':>8}")
    print("-" * 80)
    for idx in indices:
        idx = int(idx)
        t = str(raw_df['datetime'][idx])[11:16]
        if t in correct:
            c = correct[t]["zl12"]
            ok_wan = "✅" if abs(float(zl12_wan[idx]) - c) < 1.0 else "❌"
            ok_yuan = "✅" if abs(float(zl12_yuan[idx]) - c) < 1.0 else "❌"
            print(f"{t:<8} {zl12_wan[idx]:>15.2f} {zl12_yuan[idx]:>15.2f} {c:>15.2f} {ok_wan:>8} {ok_yuan:>8}")
    
    # 也检查ADX
    print(f"\n20260522 ADX对比:")
    from core.tdx import tdx_ref
    
    n = 14
    m = 6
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
    
    tr_sum = tdx_sum(tr_arr, n)
    dmp_sum = tdx_sum(dm_plus, n)
    dmm_sum = tdx_sum(dm_minus, n)
    
    pdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmp_sum / tr_sum * 100, np.nan)
    mdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmm_sum / tr_sum * 100, np.nan)
    
    dx_arr = np.where((~np.isnan(pdi)) & (~np.isnan(mdi)) & ((pdi + mdi) != 0),
                      np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    
    adx = tdx_ma(dx_arr, m)
    
    print(f"{'时间':<8} {'ADX(计算)':>10} {'ADX(正确)':>10} {'对?':>6}")
    print("-" * 40)
    for idx in indices:
        idx = int(idx)
        t = str(raw_df['datetime'][idx])[11:16]
        if t in correct:
            c = correct[t]["adx"]
            ok = "✅" if abs(float(adx[idx]) - c) < 0.1 else "❌"
            print(f"{t:<8} {adx[idx]:>10.2f} {c:>10.2f} {ok:>6}")
    
    # 也检查RSI3
    print(f"\n20260522 RSI3对比:")
    from engines.factors.validated.rsi.rsi import compute_rsi_single
    
    rsi1, rsi2, rsi3 = compute_rsi_single(close_arr=close, n1=6, n2=12, n3=24)
    
    print(f"{'时间':<8} {'RSI3(计算)':>10} {'RSI3(正确)':>10} {'对?':>6}")
    print("-" * 40)
    for idx in indices:
        idx = int(idx)
        t = str(raw_df['datetime'][idx])[11:16]
        if t in correct:
            c = correct[t]["rsi3"]
            ok = "✅" if abs(float(rsi3[idx]) - c) < 0.1 else "❌"
            print(f"{t:<8} {rsi3[idx]:>10.2f} {c:>10.2f} {ok:>6}")


if __name__ == "__main__":
    main()
