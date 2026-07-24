#!/usr/bin/env python3
"""
排查000637 ADX=35.40 vs 通达信39.41的差异
可能原因：
1. 通达信显示的是前一天（光标所在位置）的值
2. 通达信ADX可能不是MA而是SMA
3. 通达信SUM可能不是简单rolling sum而是递推式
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
# 方法1: ADX = MA(DX, M) - 当前实现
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

adx_ma = _ma_tdx(dx_arr, M)

# ============================================================
# 方法2: ADX = SMA(DX, M, 1) - 如果通达信实际用SMA
# ============================================================
adx_sma = tdx_sma(dx_arr, M, 1)

# ============================================================
# 方法3: 递推式SUM (通达信可能用递推而不是rolling)
# SUM[i] = SUM[i-1] + X[i] - X[i-N]
# ============================================================
def sum_recursive(arr, n):
    """递推式SUM - 更接近通达信底层实现"""
    result = np.full(len(arr), np.nan)
    s = 0.0
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            # NaN处理：通达信递推时遇到NaN，跳过
            if i >= n and not np.isnan(arr[i - n]):
                s -= arr[i - n]
            result[i] = s
        else:
            s += arr[i]
            if i >= n:
                if not np.isnan(arr[i - n]):
                    s -= arr[i - n]
            result[i] = s
    return result

tr_sum_rec = sum_recursive(tr_arr, N)
dmp_sum_rec = sum_recursive(dm_plus, N)
dmm_sum_rec = sum_recursive(dm_minus, N)

pdi_rec = np.full(len_arr, np.nan)
mdi_rec = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(tr_sum_rec[i]) and tr_sum_rec[i] != 0.0:
        pdi_rec[i] = dmp_sum_rec[i] / tr_sum_rec[i] * 100
        mdi_rec[i] = dmm_sum_rec[i] / tr_sum_rec[i] * 100

dx_rec = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi_rec[i]) and not np.isnan(mdi_rec[i]):
        pd_md = pdi_rec[i] + mdi_rec[i]
        if pd_md != 0.0:
            dx_rec[i] = abs(pdi_rec[i] - mdi_rec[i]) / pd_md * 100

adx_rec_ma = _ma_tdx(dx_rec, M)
adx_rec_sma = tdx_sma(dx_rec, M, 1)

# ============================================================
# 打印对比
# ============================================================
print("=" * 90)
print("000637 最后15天 ADX - 多种方法对比")
print("=" * 90)
print(f"{'日期':>12s} {'DX':>8s} {'ADX(MA)':>8s} {'ADX(SMA)':>9s} {'DX_rec':>8s} {'ADX_rec_MA':>10s} {'ADX_rec_SMA':>11s}")
print("-" * 90)

for i in range(len_arr - 15, len_arr):
    dx_str = f"{dx_arr[i]:.2f}" if not np.isnan(dx_arr[i]) else "NaN"
    ma_str = f"{adx_ma[i]:.2f}" if not np.isnan(adx_ma[i]) else "NaN"
    sma_str = f"{adx_sma[i]:.2f}" if not np.isnan(adx_sma[i]) else "NaN"
    dxr_str = f"{dx_rec[i]:.2f}" if not np.isnan(dx_rec[i]) else "NaN"
    rec_ma_str = f"{adx_rec_ma[i]:.2f}" if not np.isnan(adx_rec_ma[i]) else "NaN"
    rec_sma_str = f"{adx_rec_sma[i]:.2f}" if not np.isnan(adx_rec_sma[i]) else "NaN"
    print(f"{df['date'][i]:>12s} {dx_str:>8s} {ma_str:>8s} {sma_str:>9s} {dxr_str:>8s} {rec_ma_str:>10s} {rec_sma_str:>11s}")

print(f"\n通达信预期值: 39.41")

# ============================================================
# 检查SUM差异 - rolling vs recursive
# ============================================================
print("\n" + "=" * 90)
print("SUM对比: rolling vs recursive (TR_SUM)")
print("=" * 90)

# 找有差异的位置
diff_count = 0
max_diff = 0.0
for i in range(len_arr):
    if not np.isnan(tr_sum[i]) and not np.isnan(tr_sum_rec[i]):
        diff = abs(tr_sum[i] - tr_sum_rec[i])
        max_diff = max(max_diff, diff)
        if diff > 0.001:
            diff_count += 1
            if diff_count <= 5:
                print(f"  Day {i}: rolling={tr_sum[i]:.4f}, recursive={tr_sum_rec[i]:.4f}, diff={diff:.6f}")

print(f"  SUM差异总数: {diff_count}, 最大差异: {max_diff:.10f}")

# ============================================================
# 关键：检查通达信SUM对NaN的处理
# ============================================================
print("\n" + "=" * 90)
print("关键分析: TR[0]=NaN时SUM的行为差异")
print("=" * 90)

# TR[0] = NaN (因为没有REF数据)
print(f"  TR[0] = {tr_arr[0]} (NaN)")
print(f"  TR[1] = {tr_arr[1]:.2f}")

# 当i=13 (第一个完整14天窗口):
# rolling: sum = TR[0]+TR[1]+...+TR[13], 跳过NaN(TR[0]) = TR[1]+...+TR[13] = 13个值
# recursive: sum = 0 + TR[1]+...+TR[13] = 13个值 (因为TR[0]=NaN没加到s里)
# 但当i=14时:
# rolling: sum = TR[1]+...+TR[14] = 14个值
# recursive: s += TR[14]; s -= TR[0] (但TR[0]=NaN, 不减) = TR[1]+...+TR[14] = 14个值

# 当i=14, 且TR[0]是NaN时:
# rolling sum: TR[1]+...+TR[14]
# recursive: s(TR[1]+...+TR[13]) + TR[14] - TR[0](NaN, skip) = TR[1]+...+TR[14]
# 结果一样！

# 但是如果中间有NaN呢？
print("\n  模拟中间NaN场景:")
test = np.array([10.0, 20.0, np.nan, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0,
                 100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0])
n = 5
r_rolling = _sum_tdx(test, n)
r_recursive = sum_recursive(test, n)

print(f"  输入: {test[:10]}... (N={n})")
for i in range(len(test)):
    r_str = f"{r_rolling[i]:.1f}" if not np.isnan(r_rolling[i]) else "NaN"
    rec_str = f"{r_recursive[i]:.1f}" if not np.isnan(r_recursive[i]) else "NaN"
    diff = abs(r_rolling[i] - r_recursive[i]) if not np.isnan(r_rolling[i]) and not np.isnan(r_recursive[i]) else 0
    marker = " ← 差异!" if diff > 0.001 else ""
    print(f"    i={i:2d}: rolling={r_str:>6s}, recursive={rec_str:>6s}{marker}")
