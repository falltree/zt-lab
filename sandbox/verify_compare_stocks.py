#!/usr/bin/env python3
"""
对比正确股票(300597)和错误股票(000711)的ADX计算过程
找出差异原因
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.tdx import tdx_sum, tdx_ma


def load_min60_data(symbol):
    raw_path = PathGuard.get_raw_path("min60")
    parts = []
    for yd in sorted(raw_path.glob("year=*")):
        for md in sorted(yd.glob("month=*")):
            p = md / "data.parquet"
            if not p.exists():
                continue
            df = pl.scan_parquet(p).filter(pl.col("symbol") == symbol).collect()
            if len(df) > 0:
                parts.append(df)
    df = pl.concat(parts, rechunk=True).sort("datetime")
    return df


def compute_dmi_debug(high, low, close, n=14, m=6, label=""):
    """计算DMI并输出调试信息"""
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
    
    return pdi, mdi, adx, dx_arr, tr_arr, tr_sum, dmp_sum, dmm_sum


def main():
    # 000711 (错误)
    df1 = load_min60_data("000711")
    high1 = df1['high'].to_numpy()
    low1 = df1['low'].to_numpy()
    close1 = df1['close'].to_numpy()
    
    # 300597 (正确)
    df2 = load_min60_data("300597")
    high2 = df2['high'].to_numpy()
    low2 = df2['low'].to_numpy()
    close2 = df2['close'].to_numpy()
    
    pdi1, mdi1, adx1, dx1, tr1, trs1, dmps1, dmms1 = compute_dmi_debug(high1, low1, close1, label="000711")
    pdi2, mdi2, adx2, dx2, tr2, trs2, dmps2, dmms2 = compute_dmi_debug(high2, low2, close2, label="300597")
    
    target = date(2026, 5, 22)
    
    # 000711
    mask1 = df1['datetime'].dt.date() == target
    indices1 = np.where(mask1.to_numpy())[0]
    
    # 300597
    mask2 = df2['datetime'].dt.date() == target
    indices2 = np.where(mask2.to_numpy())[0]
    
    print("=" * 100)
    print("000711 (错误) - 20260522")
    print("=" * 100)
    print(f"{'时间':<8} {'PDI':>8} {'MDI':>8} {'DX':>8} {'ADX':>8} {'TR_SUM':>10} {'DMP_SUM':>10} {'DMM_SUM':>10}")
    print("-" * 80)
    for idx in indices1:
        idx = int(idx)
        t = str(df1['datetime'][idx])[11:16]
        print(f"{t:<8} {pdi1[idx]:>8.2f} {mdi1[idx]:>8.2f} {dx1[idx]:>8.2f} {adx1[idx]:>8.2f} {trs1[idx]:>10.4f} {dmps1[idx]:>10.4f} {dmms1[idx]:>10.4f}")
    
    print(f"\n{'='*100}")
    print("300597 (正确) - 20260522")
    print("=" * 100)
    print(f"{'时间':<8} {'PDI':>8} {'MDI':>8} {'DX':>8} {'ADX':>8} {'TR_SUM':>10} {'DMP_SUM':>10} {'DMM_SUM':>10}")
    print("-" * 80)
    for idx in indices2:
        idx = int(idx)
        t = str(df2['datetime'][idx])[11:16]
        print(f"{t:<8} {pdi2[idx]:>8.2f} {mdi2[idx]:>8.2f} {dx2[idx]:>8.2f} {adx2[idx]:>8.2f} {trs2[idx]:>10.4f} {dmps2[idx]:>10.4f} {dmms2[idx]:>10.4f}")
    
    # 检查000711前几天的DX序列 - 看是否有异常值
    print(f"\n{'='*100}")
    print("000711 - 最近20个DX值")
    print("=" * 100)
    for i in range(-20, 0):
        idx = len(close1) + i
        t = str(df1['datetime'][idx])
        print(f"  {t}: DX={dx1[idx]:.4f} PDI={pdi1[idx]:.4f} MDI={mdi1[idx]:.4f} ADX={adx1[idx]:.4f}")
    
    print(f"\n{'='*100}")
    print("300597 - 最近20个DX值")
    print("=" * 100)
    for i in range(-20, 0):
        idx = len(close2) + i
        t = str(df2['datetime'][idx])
        print(f"  {t}: DX={dx2[idx]:.4f} PDI={pdi2[idx]:.4f} MDI={mdi2[idx]:.4f} ADX={adx2[idx]:.4f}")
    
    # 检查000711的DX是否有异常大的值
    print(f"\n{'='*100}")
    print("000711 - DX值统计")
    print("=" * 100)
    valid_dx = dx1[~np.isnan(dx1)]
    print(f"  DX min: {valid_dx.min():.4f}")
    print(f"  DX max: {valid_dx.max():.4f}")
    print(f"  DX mean: {valid_dx.mean():.4f}")
    print(f"  DX > 100 的数量: {np.sum(valid_dx > 100)}")
    print(f"  DX > 200 的数量: {np.sum(valid_dx > 200)}")
    
    # 检查DX > 100的位置
    high_dx = np.where(dx1 > 100)[0]
    if len(high_dx) > 0:
        print(f"\n  DX > 100 的位置 (前10个):")
        for idx in high_dx[:10]:
            idx = int(idx)
            t = str(df1['datetime'][idx])
            print(f"    {t}: DX={dx1[idx]:.4f} PDI={pdi1[idx]:.4f} MDI={mdi1[idx]:.4f} TR_SUM={trs1[idx]:.4f} DMP_SUM={dmps1[idx]:.4f} DMM_SUM={dmms1[idx]:.4f}")


if __name__ == "__main__":
    main()
