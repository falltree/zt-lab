#!/usr/bin/env python3
"""
验证000637 daily ADX计算
从raw缓存读取数据，手动计算DMI，对比factor缓存
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx

# ============================================================
# 读取000637 raw数据
# ============================================================
df_raw = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/daily/**/*.parquet').filter(
    pl.col("symbol") == "000637"
).collect().sort("date")

print(f"000637 raw数据: {len(df_raw)} 行")
print(f"日期范围: {df_raw['date'][0]} ~ {df_raw['date'][-1]}")

high = df_raw['high'].to_numpy().astype(np.float64)
low = df_raw['low'].to_numpy().astype(np.float64)
close = df_raw['close'].to_numpy().astype(np.float64)

N, M = 14, 6
len_arr = len(close)

# ============================================================
# 手动计算DMI
# ============================================================
tr_arr = np.full(len_arr, np.nan)
hd_arr = np.full(len_arr, np.nan)
ld_arr = np.full(len_arr, np.nan)
for i in range(1, len_arr):
    tr_arr[i] = max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
    hd_arr[i] = high[i] - high[i-1]
    ld_arr[i] = low[i-1] - low[i]

dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)

tr_sum = _sum_tdx(tr_arr, N)
dmp_sum = _sum_tdx(dm_plus, N)
dmm_sum = _sum_tdx(dm_minus, N)

pdi = np.full(len_arr, np.nan)
mdi = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
        pdi[i] = dmp_sum[i] / tr_sum[i] * 100
        mdi[i] = dmm_sum[i] / tr_sum[i] * 100

dx_arr = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

adx_manual = _ma_tdx(dx_arr, M)

# ============================================================
# 读取factor缓存
# ============================================================
print("\n" + "=" * 70)
print("对比手动计算 vs factor缓存 (000637 daily)")
print("=" * 70)

df_factor = pl.scan_parquet('/home/falltree/zt-lab/storage/factors/daily/**/*.parquet').filter(
    pl.col("symbol") == "000637"
).collect().sort("date")

print(f"Factor缓存: {len(df_factor)} 行")

if 'adx' in df_factor.columns:
    factor_adx = df_factor['adx'].to_numpy()

    # 对比最后20个值
    print(f"\n最后20个ADX对比:")
    n_compare = min(20, len(factor_adx), len_arr)
    for i in range(len(factor_adx) - n_compare, len(factor_adx)):
        idx = i  # factor和raw应该对齐
        if idx < len_arr:
            m_val = adx_manual[idx]
            f_val = factor_adx[idx]
            m_str = f"{m_val:.2f}" if not np.isnan(m_val) else "NaN"
            f_str = f"{f_val:.2f}" if not np.isnan(f_val) else "NaN"
            diff = abs(m_val - f_val) if not np.isnan(m_val) and not np.isnan(f_val) else float('inf')
            match = "✓" if diff < 0.01 else "✗"
            date_str = str(df_raw['date'][idx]) if idx < len(df_raw) else "?"
            print(f"  {date_str}: 手动={m_str:>6s}, 缓存={f_str:>6s}, 差异={diff:.4f} {match}")

    # 统计整体差异
    max_diff = 0.0
    mismatch_count = 0
    total_compared = 0
    for i in range(min(len(factor_adx), len_arr)):
        m_val = adx_manual[i]
        f_val = factor_adx[i]
        if not np.isnan(m_val) and not np.isnan(f_val):
            diff = abs(m_val - f_val)
            max_diff = max(max_diff, diff)
            total_compared += 1
            if diff > 0.01:
                mismatch_count += 1

    print(f"\n整体统计:")
    print(f"  对比数: {total_compared}")
    print(f"  最大差异: {max_diff:.6f}")
    print(f"  不匹配数(>0.01): {mismatch_count}")

    if mismatch_count == 0:
        print("  ✓ 所有ADX值完全匹配！")
    else:
        print("  ✗ 存在不匹配！")

        # 找出最大的几个差异
        diffs = []
        for i in range(min(len(factor_adx), len_arr)):
            m_val = adx_manual[i]
            f_val = factor_adx[i]
            if not np.isnan(m_val) and not np.isnan(f_val):
                diff = abs(m_val - f_val)
                if diff > 0.01:
                    diffs.append((i, diff, m_val, f_val))
        diffs.sort(key=lambda x: -x[1])
        print(f"\n  最大差异的5个位置:")
        for idx, diff, m_val, f_val in diffs[:5]:
            date_str = str(df_raw['date'][idx]) if idx < len(df_raw) else "?"
            print(f"    Day {idx} ({date_str}): 手动={m_val:.4f}, 缓存={f_val:.4f}, 差异={diff:.4f}")

# ============================================================
# 检查数据中是否有异常NaN
# ============================================================
print("\n" + "=" * 70)
print("数据质量检查 (000637)")
print("=" * 70)

nan_count_close = np.sum(np.isnan(close))
nan_count_high = np.sum(np.isnan(high))
nan_count_low = np.sum(np.isnan(low))
print(f"  close NaN数: {nan_count_close}")
print(f"  high NaN数: {nan_count_high}")
print(f"  low NaN数: {nan_count_low}")

# 检查是否有0值（可能导致除0）
zero_close = np.sum(close == 0.0)
zero_high = np.sum(high == 0.0)
zero_low = np.sum(low == 0.0)
print(f"  close=0数: {zero_close}")
print(f"  high=0数: {zero_high}")
print(f"  low=0数: {zero_low}")

# 检查数据是否按日期排序
dates = df_raw['date'].to_list()
is_sorted = all(dates[i] <= dates[i+1] for i in range(len(dates)-1))
print(f"  日期排序: {'✓ 正确' if is_sorted else '✗ 未排序!'}")

# 检查是否有重复日期
unique_dates = len(set(dates))
print(f"  唯一日期数: {unique_dates}/{len(dates)} {'✓' if unique_dates == len(dates) else '✗ 有重复!'}")
