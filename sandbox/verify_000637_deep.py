#!/usr/bin/env python3
"""
深入排查000637 ADX差异
尝试通达信可能的SUM变体：NaN当作0处理
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx
from core.tdx_recursive import tdx_sma

# ============================================================
# 读取000637通达信原始日线文件
# ============================================================
filepath = '/home/falltree/tdxraw/daily/SZ#000637.txt'
rows = []
with open(filepath, 'r', encoding='gbk') as f:
    lines = f.readlines()
    for line in lines[2:]:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) >= 7:
            rows.append({
                'date': parts[0].strip(),
                'high': float(parts[2]),
                'low': float(parts[3]),
                'close': float(parts[4]),
            })

import polars as pl
df = pl.DataFrame(rows).sort('date')

high = df['high'].to_numpy().astype(np.float64)
low = df['low'].to_numpy().astype(np.float64)
close = df['close'].to_numpy().astype(np.float64)

N, M = 14, 6
len_arr = len(close)

# ============================================================
# 方法A: SUM跳过NaN (当前实现) + MA
# ============================================================
tr_arr = np.full(len_arr, np.nan)
hd_arr = np.full(len_arr, np.nan)
ld_arr = np.full(len_arr, np.nan)
for i in range(1, len_arr):
    ref_close = close[i-1]
    ref_high = high[i-1]
    ref_low = low[i-1]
    tr_arr[i] = max(high[i]-low[i], abs(high[i]-ref_close), abs(low[i]-ref_close))
    hd_arr[i] = high[i] - ref_high
    ld_arr[i] = ref_low - low[i]

dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)

# 方法A: SUM跳过NaN
tr_sum_a = _sum_tdx(tr_arr, N)
dmp_sum_a = _sum_tdx(dm_plus, N)
dmm_sum_a = _sum_tdx(dm_minus, N)

pdi_a = np.full(len_arr, np.nan)
mdi_a = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(tr_sum_a[i]) and tr_sum_a[i] != 0.0:
        pdi_a[i] = dmp_sum_a[i] / tr_sum_a[i] * 100
        mdi_a[i] = dmm_sum_a[i] / tr_sum_a[i] * 100

dx_a = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi_a[i]) and not np.isnan(mdi_a[i]):
        pd_md = pdi_a[i] + mdi_a[i]
        if pd_md != 0.0:
            dx_a[i] = abs(pdi_a[i] - mdi_a[i]) / pd_md * 100

adx_a_ma = _ma_tdx(dx_a, M)
adx_a_sma = tdx_sma(dx_a, M, 1)

# ============================================================
# 方法B: SUM把NaN当0处理
# ============================================================
def sum_nan_as_zero(arr, n):
    """SUM函数 - NaN当作0处理"""
    arr_fixed = np.where(np.isnan(arr), 0.0, arr)
    result = np.zeros(len(arr))
    for i in range(len(arr)):
        if i < n - 1:
            result[i] = np.sum(arr_fixed[:i+1])
        else:
            result[i] = np.sum(arr_fixed[i-n+1:i+1])
    return result

tr_sum_b = sum_nan_as_zero(tr_arr, N)
dmp_sum_b = sum_nan_as_zero(dm_plus, N)
dmm_sum_b = sum_nan_as_zero(dm_minus, N)

pdi_b = np.full(len_arr, np.nan)
mdi_b = np.full(len_arr, np.nan)
for i in range(len_arr):
    if tr_sum_b[i] != 0.0:
        pdi_b[i] = dmp_sum_b[i] / tr_sum_b[i] * 100
        mdi_b[i] = dmm_sum_b[i] / tr_sum_b[i] * 100

dx_b = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi_b[i]) and not np.isnan(mdi_b[i]):
        pd_md = pdi_b[i] + mdi_b[i]
        if pd_md != 0.0:
            dx_b[i] = abs(pdi_b[i] - mdi_b[i]) / pd_md * 100

adx_b_ma = _ma_tdx(dx_b, M)
adx_b_sma = tdx_sma(dx_b, M, 1)

# ============================================================
# 方法C: 通达信递推式SUM (NaN当0, 递推)
# SUM[i] = SUM[i-1] + X[i] - X[i-N]
# 当X[i-N]是NaN时，当作0减去
# ============================================================
def sum_recursive_nan0(arr, n):
    """递推式SUM - NaN当作0"""
    arr_fixed = np.where(np.isnan(arr), 0.0, arr)
    result = np.zeros(len(arr))
    s = 0.0
    for i in range(len(arr)):
        s += arr_fixed[i]
        if i >= n:
            s -= arr_fixed[i - n]
        result[i] = s
    return result

tr_sum_c = sum_recursive_nan0(tr_arr, N)
dmp_sum_c = sum_recursive_nan0(dm_plus, N)
dmm_sum_c = sum_recursive_nan0(dm_minus, N)

pdi_c = np.full(len_arr, np.nan)
mdi_c = np.full(len_arr, np.nan)
for i in range(len_arr):
    if tr_sum_c[i] != 0.0:
        pdi_c[i] = dmp_sum_c[i] / tr_sum_c[i] * 100
        mdi_c[i] = dmm_sum_c[i] / tr_sum_c[i] * 100

dx_c = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi_c[i]) and not np.isnan(mdi_c[i]):
        pd_md = pdi_c[i] + mdi_c[i]
        if pd_md != 0.0:
            dx_c[i] = abs(pdi_c[i] - mdi_c[i]) / pd_md * 100

adx_c_ma = _ma_tdx(dx_c, M)
adx_c_sma = tdx_sma(dx_c, M, 1)

# ============================================================
# 方法D: SUM递推 + ADX用EMA平滑
# ============================================================
from core.tdx_recursive import tdx_ema
adx_d_ema = tdx_ema(dx_a, M)

# ============================================================
# 打印对比
# ============================================================
print("=" * 100)
print("000637 最后15天 ADX - 多种方法对比 (目标: 39.41)")
print("=" * 100)
header = f"{'日期':>12s} {'A:MA':>7s} {'A:SMA':>7s} {'B:MA':>7s} {'B:SMA':>7s} {'C:MA':>7s} {'C:SMA':>7s} {'D:EMA':>7s}"
print(header)
print("-" * 100)

for i in range(len_arr - 15, len_arr):
    def fmt(v):
        return f"{v:.2f}" if not np.isnan(v) else "NaN"
    print(f"{df['date'][i]:>12s} {fmt(adx_a_ma[i]):>7s} {fmt(adx_a_sma[i]):>7s} "
          f"{fmt(adx_b_ma[i]):>7s} {fmt(adx_b_sma[i]):>7s} "
          f"{fmt(adx_c_ma[i]):>7s} {fmt(adx_c_sma[i]):>7s} "
          f"{fmt(adx_d_ema[i]):>7s}")

print(f"\n通达信预期值: 39.41")
print(f"""
方法说明:
  A: SUM跳过NaN + MA(当前实现)
  B: SUM把NaN当0 + MA
  C: SUM递推NaN当0 + MA
  D: SUM跳过NaN + EMA
""")

# ============================================================
# 精确查找哪个方法在最后一天最接近39.41
# ============================================================
print("=" * 100)
print("最后一天(2026/05/22)各方法ADX值 vs 通达信39.41")
print("=" * 100)

methods = {
    'A: SUM(skip NaN) + MA': adx_a_ma[-1],
    'A: SUM(skip NaN) + SMA(6,1)': adx_a_sma[-1],
    'B: SUM(NaN=0) + MA': adx_b_ma[-1],
    'B: SUM(NaN=0) + SMA(6,1)': adx_b_sma[-1],
    'C: SUM(rec NaN0) + MA': adx_c_ma[-1],
    'C: SUM(rec NaN0) + SMA(6,1)': adx_c_sma[-1],
    'D: SUM(skip NaN) + EMA(6)': adx_d_ema[-1],
}

target = 39.41
for name, val in sorted(methods.items(), key=lambda x: abs(x[1] - target) if not np.isnan(x[1]) else 999):
    diff = abs(val - target) if not np.isnan(val) else float('inf')
    print(f"  {name:30s} = {val:.2f}, 差异={diff:.2f} {'← 最接近' if diff < 1.0 else ''}")

# ============================================================
# 检查前一天(2026/05/21)的值
# ============================================================
print(f"\n前一天(2026/05/21)各方法ADX值:")
for name, arr in [('A:MA', adx_a_ma), ('A:SMA', adx_a_sma), ('B:MA', adx_b_ma),
                   ('B:SMA', adx_b_sma), ('C:MA', adx_c_ma), ('C:SMA', adx_c_sma),
                   ('D:EMA', adx_d_ema)]:
    val = arr[-2]
    diff = abs(val - target) if not np.isnan(val) else float('inf')
    print(f"  {name:10s} = {val:.2f}, 差异={diff:.2f} {'← 最接近' if diff < 1.0 else ''}")
