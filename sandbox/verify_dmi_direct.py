#!/usr/bin/env python3
"""
用因子算法直接计算ADX - 不经过rebuild逻辑
从通达信源数据读取，直接调用compute_dmi_single
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from engines.factors.validated.dmi.dmi import compute_dmi_single


def read_tdx_daily(filepath):
    with open(filepath, 'rb') as f:
        content = f.read()
    text = content.decode('gbk')
    lines = text.strip().split('\n')
    
    dates, highs, lows, closes = [], [], [], []
    for line in lines[2:]:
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


def main():
    # 000637 daily
    print("=" * 80)
    print("000637 daily - 用因子算法直接计算ADX")
    print("=" * 80)
    
    tdx_file = Path("/home/falltree/tdxraw/daily/SZ#000637.txt")
    dates, high, low, close = read_tdx_daily(tdx_file)
    
    print(f"数据行数: {len(close)}")
    print(f"最后5天收盘: {close[-5:]}")
    
    # 直接调用因子算法
    pdi, mdi, adx = compute_dmi_single(high, low, close, n=14, m=6)
    
    print(f"\n最后10天:")
    print(f"{'日期':<12} {'PDI':>8} {'MDI':>8} {'ADX':>8}")
    print("-" * 40)
    for i in range(-10, 0):
        d = dates[i]
        p = f"{pdi[i]:.2f}" if not np.isnan(pdi[i]) else "NaN"
        m = f"{mdi[i]:.2f}" if not np.isnan(mdi[i]) else "NaN"
        a = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
        print(f"{d:<12} {p:>8} {m:>8} {a:>8}")
    
    print(f"\n通达信正确值: ADX = 39.41")
    print(f"因子算法计算: ADX = {adx[-1]:.2f}")
    
    # 也从raw parquet读取数据计算
    print("\n" + "=" * 80)
    print("000637 daily - 从raw parquet计算ADX")
    print("=" * 80)
    
    import polars as pl
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    parts = []
    for yd in sorted(raw_path.glob("year=*")):
        for md in sorted(yd.glob("month=*")):
            p = md / "data.parquet"
            if not p.exists():
                continue
            df = pl.scan_parquet(p).filter(pl.col("symbol") == "000637").collect()
            if len(df) > 0:
                parts.append(df)
    
    df = pl.concat(parts, rechunk=True).sort("date")
    high2 = df['high'].to_numpy()
    low2 = df['low'].to_numpy()
    close2 = df['close'].to_numpy()
    
    print(f"数据行数: {len(close2)}")
    
    pdi2, mdi2, adx2 = compute_dmi_single(high2, low2, close2, n=14, m=6)
    
    print(f"\n最后10天:")
    for i in range(-10, 0):
        d = str(df['date'][i])
        p = f"{pdi2[i]:.2f}" if not np.isnan(pdi2[i]) else "NaN"
        m = f"{mdi2[i]:.2f}" if not np.isnan(mdi2[i]) else "NaN"
        a = f"{adx2[i]:.2f}" if not np.isnan(adx2[i]) else "NaN"
        print(f"  {d}: PDI={p} MDI={m} ADX={a}")
    
    print(f"\n通达信正确值: ADX = 39.41")
    print(f"因子算法(raw): ADX = {adx2[-1]:.2f}")
    
    # 对比两组数据
    print("\n" + "=" * 80)
    print("对比通达信源数据 vs raw parquet数据")
    print("=" * 80)
    print(f"通达信行数: {len(close)}, raw行数: {len(close2)}")
    
    # 对比最后5天的high/low/close
    print(f"\n最后5天对比:")
    print(f"{'日期':<12} {'H(tdx)':>8} {'H(raw)':>8} {'L(tdx)':>8} {'L(raw)':>8} {'C(tdx)':>8} {'C(raw)':>8}")
    for i in range(-5, 0):
        h1 = high[i]
        h2 = high2[i]
        l1 = low[i]
        l2 = low2[i]
        c1 = close[i]
        c2 = close2[i]
        d = dates[i]
        print(f"{d:<12} {h1:>8.2f} {h2:>8.2f} {l1:>8.2f} {l2:>8.2f} {c1:>8.2f} {c2:>8.2f}")


if __name__ == "__main__":
    main()
