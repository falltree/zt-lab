#!/usr/bin/env python3
"""
深入验证因子计算结果
1. 检查raw数据是否正确
2. 检查全量计算结果
3. 对比通达信正确值
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard


def check_raw_data():
    """检查raw数据是否正确"""
    print("=" * 80)
    print("1. 检查raw数据 - 000637 daily")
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
    
    if not raw_parts:
        print("❌ 无数据")
        return None
    
    raw_df = pl.concat(raw_parts, rechunk=True)
    raw_df = raw_df.sort("date")
    
    print(f"总行数: {len(raw_df)}")
    print(f"日期范围: {raw_df['date'][0]} ~ {raw_df['date'][-1]}")
    
    # 检查最近几天的数据
    recent = raw_df.tail(5)
    print(f"\n最近5天数据:")
    for row in recent.iter_rows(named=True):
        print(f"  {row['date']}: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f} vol={row['volume']} amount={row['amount']}")
    
    # 检查是否有NaN
    for col in ['open', 'high', 'low', 'close', 'volume']:
        nan_count = raw_df[col].null_count()
        if nan_count > 0:
            print(f"  ⚠️ {col} 有 {nan_count} 个空值")
    
    return raw_df


def check_min60_raw_data():
    """检查min60 raw数据"""
    print("\n" + "=" * 80)
    print("2. 检查raw数据 - 000711 min60")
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
        return None
    
    raw_df = pl.concat(raw_parts, rechunk=True)
    raw_df = raw_df.sort("datetime")
    
    print(f"总行数: {len(raw_df)}")
    print(f"日期范围: {raw_df['datetime'][0]} ~ {raw_df['datetime'][-1]}")
    
    # 检查20260522的数据
    target = date(2026, 5, 22)
    rows = raw_df.filter(pl.col("datetime").dt.date() == target)
    print(f"\n20260522 数据:")
    for row in rows.iter_rows(named=True):
        t = str(row["datetime"])
        print(f"  {t}: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f} vol={row['volume']}")
    
    # 检查时间点
    times = [str(t)[11:16] for t in rows["datetime"].to_list()]
    print(f"\n时间点: {times}")
    expected = ['10:30', '11:30', '14:00', '15:00']
    print(f"正确: {times == expected}")
    
    return raw_df


def check_factor_calculation():
    """检查因子计算过程"""
    print("\n" + "=" * 80)
    print("3. 检查因子计算 - 000637 daily ADX")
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
    
    if not raw_parts:
        print("❌ 无数据")
        return
    
    raw_df = pl.concat(raw_parts, rechunk=True)
    raw_df = raw_df.sort("date")
    
    # 手动计算DMI
    from core.tdx import tdx_sum, tdx_ma, tdx_ref
    
    high = raw_df['high'].to_numpy()
    low = raw_df['low'].to_numpy()
    close = raw_df['close'].to_numpy()
    
    # TR
    ref_close = tdx_ref(close, 1)
    ref_high = tdx_ref(high, 1)
    ref_low = tdx_ref(low, 1)
    
    tr_arr = np.zeros(len(close))
    tr_arr[:] = np.nan
    hd_arr = np.zeros(len(close))
    hd_arr[:] = np.nan
    ld_arr = np.zeros(len(close))
    ld_arr[:] = np.nan
    
    for i in range(1, len(close)):
        if np.isnan(ref_close[i]):
            continue
        tr_arr[i] = max(high[i] - low[i], max(abs(high[i] - ref_close[i]), abs(low[i] - ref_close[i])))
        hd_arr[i] = high[i] - ref_high[i]
        ld_arr[i] = ref_low[i] - low[i]
    
    # DM+/DM-
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    
    n = 14
    tr_sum = tdx_sum(tr_arr, n)
    dmp_sum = tdx_sum(dm_plus, n)
    dmm_sum = tdx_sum(dm_minus, n)
    
    # PDI/MDI
    pdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmp_sum / tr_sum * 100, np.nan)
    mdi = np.where((~np.isnan(tr_sum)) & (tr_sum != 0), dmm_sum / tr_sum * 100, np.nan)
    
    # DX
    dx_arr = np.where((~np.isnan(pdi)) & (~np.isnan(mdi)) & ((pdi + mdi) != 0),
                      np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    
    # ADX
    adx = tdx_ma(dx_arr, 6)
    
    # 检查最后几个值
    target_idx = len(close) - 1  # 20260522
    print(f"\n最后5个ADX值:")
    for i in range(max(0, target_idx - 4), target_idx + 1):
        print(f"  {raw_df['date'][i]}: ADX={adx[i]:.4f} DX={dx_arr[i]:.4f} PDI={pdi[i]:.4f} MDI={mdi[i]:.4f}")
    
    print(f"\n通达信正确值: ADX = 39.41")
    print(f"计算值: ADX = {adx[target_idx]:.2f}")
    print(f"差异: {abs(float(adx[target_idx]) - 39.41):.4f}")
    
    # 检查tdx_sum的行为
    print(f"\n--- 检查tdx_sum ---")
    print(f"tr_sum最后5个: {tr_sum[-5:]}")
    print(f"dmp_sum最后5个: {dmp_sum[-5:]}")
    print(f"dmm_sum最后5个: {dmm_sum[-5:]}")
    
    # 检查tdx_ma的行为
    print(f"\n--- 检查tdx_ma ---")
    print(f"dx_arr最后10个: {dx_arr[-10:]}")
    print(f"adx最后10个: {adx[-10:]}")


def check_tdx_source():
    """检查通达信源数据"""
    print("\n" + "=" * 80)
    print("4. 检查通达信源数据 - 000637")
    print("=" * 80)
    
    tdx_path = Path("/home/falltree/tdxraw/daily")
    
    # 找到000637的文件
    for prefix in ["SZ#000637", "sz#000637", "SZ#000637"]:
        f = tdx_path / f"{prefix}.txt"
        if f.exists():
            print(f"找到文件: {f}")
            # 读取最后几行
            with open(f, 'rb') as fh:
                content = fh.read()
            text = content.decode('gbk')
            lines = text.strip().split('\n')
            print(f"总行数: {len(lines)}")
            print(f"最后5行:")
            for line in lines[-5:]:
                print(f"  {line}")
            break
    else:
        print("❌ 未找到000637的通达信源文件")
        # 列出所有SZ#000开头的文件
        sz_files = list(tdx_path.glob("SZ#0006*")) + list(tdx_path.glob("sz#0006*"))
        print(f"SZ#0006开头的文件: {[f.name for f in sz_files[:10]]}")


if __name__ == "__main__":
    check_raw_data()
    check_min60_raw_data()
    check_factor_calculation()
    check_tdx_source()
