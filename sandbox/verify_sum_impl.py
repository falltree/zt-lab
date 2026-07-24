#!/usr/bin/env python3
"""
验证通达信SUM函数实现是否正确
使用301680新股数据手动计算ADX，对比通达信预期值66.57
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx
from core.tdx_recursive import _sum_numba

# ============================================================
# 301680 通达信前复权日线数据 (2026/03/06上市)
# ============================================================
# 日期        开盘     最高     最低     收盘
data = [
    # Day 0: 2026/03/06 (上市日，无REF数据)
    (126.00, 147.82, 125.00, 126.71),
    # Day 1: 2026/03/09
    (115.87, 128.90, 113.80, 120.00),
    # Day 2: 2026/03/10
    (123.58, 132.99, 119.55, 122.04),
    # Day 3: 2026/03/11
    (119.66, 134.26, 115.72, 127.72),
    # Day 4: 2026/03/12
    (124.10, 133.20, 121.00, 130.27),
    # Day 5: 2026/03/13
    (126.50, 129.58, 117.01, 117.50),
    # Day 6: 2026/03/16 (第6个交易日，ADX应=66.57)
    (114.96, 119.00, 108.80, 109.00),
]

high = np.array([d[1] for d in data], dtype=np.float64)
low  = np.array([d[2] for d in data], dtype=np.float64)
close= np.array([d[3] for d in data], dtype=np.float64)

N = 14  # SUM窗口
M = 6   # MA窗口

print("=" * 70)
print("验证通达信SUM函数 - 301680新股DMI/ADX计算")
print("=" * 70)

# ============================================================
# Step 1: 计算TR, HD, LD
# ============================================================
len_arr = len(close)
tr_arr = np.full(len_arr, np.nan)
hd_arr = np.full(len_arr, np.nan)
ld_arr = np.full(len_arr, np.nan)

for i in range(1, len_arr):
    ref_close = close[i-1]
    ref_high = high[i-1]
    ref_low = low[i-1]

    tr1 = high[i] - low[i]
    tr2 = abs(high[i] - ref_close)
    tr3 = abs(low[i] - ref_close)
    tr_arr[i] = max(tr1, max(tr2, tr3))

    hd_arr[i] = high[i] - ref_high
    ld_arr[i] = ref_low - low[i]

print("\n--- TR, HD, LD ---")
for i in range(len_arr):
    tr_str = f"{tr_arr[i]:.2f}" if not np.isnan(tr_arr[i]) else "NaN"
    hd_str = f"{hd_arr[i]:.2f}" if not np.isnan(hd_arr[i]) else "NaN"
    ld_str = f"{ld_arr[i]:.2f}" if not np.isnan(ld_arr[i]) else "NaN"
    print(f"  Day {i}: TR={tr_str}, HD={hd_str}, LD={ld_str}")

# ============================================================
# Step 2: 计算DM+, DM-
# ============================================================
dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)

print("\n--- DM+, DM- ---")
for i in range(len_arr):
    print(f"  Day {i}: DM+={dm_plus[i]:.2f}, DM-={dm_minus[i]:.2f}")

# ============================================================
# Step 3: 用 _sum_tdx 计算 SUM
# ============================================================
tr_sum = _sum_tdx(tr_arr, N)
dmp_sum = _sum_tdx(dm_plus, N)
dmm_sum = _sum_tdx(dm_minus, N)

print(f"\n--- SUM(TR,{N}) using _sum_tdx ---")
for i in range(len_arr):
    print(f"  Day {i}: TR_SUM={tr_sum[i]:.2f}")

print(f"\n--- SUM(DM+,{N}) using _sum_tdx ---")
for i in range(len_arr):
    print(f"  Day {i}: DMP_SUM={dmp_sum[i]:.2f}")

print(f"\n--- SUM(DM-,{N}) using _sum_tdx ---")
for i in range(len_arr):
    print(f"  Day {i}: DMM_SUM={dmm_sum[i]:.2f}")

# ============================================================
# Step 3b: 用 _sum_numba 计算 SUM (对比)
# ============================================================
tr_sum_numba = _sum_numba(tr_arr, N, np.full(len_arr, np.nan))
dmp_sum_numba = _sum_numba(dm_plus, N, np.full(len_arr, np.nan))
dmm_sum_numba = _sum_numba(dm_minus, N, np.full(len_arr, np.nan))

print(f"\n--- SUM(TR,{N}) using _sum_numba ---")
for i in range(len_arr):
    val = tr_sum_numba[i]
    val_str = f"{val:.2f}" if not np.isnan(val) else "NaN"
    print(f"  Day {i}: TR_SUM={val_str}")

# ============================================================
# Step 4: 计算PDI, MDI
# ============================================================
pdi = np.full(len_arr, np.nan)
mdi = np.full(len_arr, np.nan)

for i in range(len_arr):
    if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
        pdi[i] = dmp_sum[i] / tr_sum[i] * 100
        mdi[i] = dmm_sum[i] / tr_sum[i] * 100

print("\n--- PDI, MDI ---")
for i in range(len_arr):
    pdi_str = f"{pdi[i]:.2f}" if not np.isnan(pdi[i]) else "NaN"
    mdi_str = f"{mdi[i]:.2f}" if not np.isnan(mdi[i]) else "NaN"
    print(f"  Day {i}: PDI={pdi_str}, MDI={mdi_str}")

# ============================================================
# Step 5: 计算DX
# ============================================================
dx_arr = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

print("\n--- DX ---")
for i in range(len_arr):
    dx_str = f"{dx_arr[i]:.2f}" if not np.isnan(dx_arr[i]) else "NaN"
    print(f"  Day {i}: DX={dx_str}")

# ============================================================
# Step 6: 计算ADX = MA(DX, 6)
# ============================================================
adx = _ma_tdx(dx_arr, M)

print(f"\n--- ADX = MA(DX, {M}) ---")
for i in range(len_arr):
    adx_str = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
    print(f"  Day {i}: ADX={adx_str}")

# ============================================================
# 验证结果
# ============================================================
print("\n" + "=" * 70)
expected_adx = 66.57
actual_adx = adx[6]
if not np.isnan(actual_adx):
    diff = abs(actual_adx - expected_adx)
    match = diff < 0.1
    print(f"Day 6 ADX: 计算={actual_adx:.2f}, 通达信预期={expected_adx:.2f}, "
          f"差异={diff:.2f}, {'✓ 匹配' if match else '✗ 不匹配'}")
else:
    print(f"Day 6 ADX: NaN (计算失败), 通达信预期={expected_adx:.2f}")

# ============================================================
# 对比两个SUM实现的差异
# ============================================================
print("\n" + "=" * 70)
print("对比 _sum_tdx vs _sum_numba 差异")
print("=" * 70)

# 测试1: 简单数组无NaN
test1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
r1_tdx = _sum_tdx(test1, 3)
r1_numba = _sum_numba(test1, 3, np.full(len(test1), np.nan))
print(f"\n测试1 - 简单数组无NaN: {test1}")
print(f"  _sum_tdx:   {r1_tdx}")
print(f"  _sum_numba: {r1_numba}")
print(f"  差异: {np.max(np.abs(r1_tdx - r1_numba)):.10f}" if not np.any(np.isnan(r1_numba)) else "  _sum_numba有NaN")

# 测试2: 首位NaN
test2 = np.array([np.nan, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
r2_tdx = _sum_tdx(test2, 3)
r2_numba = _sum_numba(test2, 3, np.full(len(test2), np.nan))
print(f"\n测试2 - 首位NaN: {test2}")
print(f"  _sum_tdx:   {r2_tdx}")
print(f"  _sum_numba: {r2_numba}")
# 比较非NaN位置
for i in range(len(test2)):
    tdx_val = r2_tdx[i]
    numba_val = r2_numba[i]
    tdx_str = f"{tdx_val:.2f}" if not np.isnan(tdx_val) else "NaN"
    numba_str = f"{numba_val:.2f}" if not np.isnan(numba_val) else "NaN"
    diff_str = ""
    if not np.isnan(tdx_val) and not np.isnan(numba_val):
        diff_str = f" 差异={abs(tdx_val - numba_val):.10f}"
    elif np.isnan(tdx_val) != np.isnan(numba_val):
        diff_str = " ← NaN处理不同!"
    print(f"  i={i}: _sum_tdx={tdx_str}, _sum_numba={numba_str}{diff_str}")

# 测试3: 中间有NaN
test3 = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                  11.0, 12.0, 13.0, 14.0, 15.0, 16.0])
r3_tdx = _sum_tdx(test3, 5)
r3_numba = _sum_numba(test3, 5, np.full(len(test3), np.nan))
print(f"\n测试3 - 中间有NaN (N=5):")
for i in range(len(test3)):
    tdx_val = r3_tdx[i]
    numba_val = r3_numba[i]
    tdx_str = f"{tdx_val:.2f}" if not np.isnan(tdx_val) else "NaN"
    numba_str = f"{numba_val:.2f}" if not np.isnan(numba_val) else "NaN"
    diff_str = ""
    if not np.isnan(tdx_val) and not np.isnan(numba_val):
        if abs(tdx_val - numba_val) > 1e-10:
            diff_str = f" ← 差异={abs(tdx_val - numba_val):.10f}"
    elif np.isnan(tdx_val) != np.isnan(numba_val):
        diff_str = " ← NaN处理不同!"
    print(f"  i={i}: _sum_tdx={tdx_str}, _sum_numba={numba_str}{diff_str}")

# ============================================================
# 关键测试: 通达信SUM递推行为验证
# ============================================================
print("\n" + "=" * 70)
print("通达信SUM递推行为验证")
print("=" * 70)
print("""
通达信 SUM(X,N) 递推公式:
  SUM[i] = SUM[i-1] + X[i] - X[i-N]  (当 i >= N)
  SUM[i] = SUM[i-1] + X[i]            (当 i < N)

这意味着:
  - 窗口不足N天时返回累计和
  - 窗口达到N天后返回固定窗口rolling sum
  - 遇到NaN时，通达信跳过NaN（不是递推式传播NaN）
""")

# 手动递推验证
test4 = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
n4 = 4
r4_tdx = _sum_tdx(test4, n4)

# 手动递推计算
manual_sum = np.full(len(test4), np.nan)
s = 0.0
for i in range(len(test4)):
    s += test4[i]
    if i >= n4:
        s -= test4[i - n4]
    manual_sum[i] = s

print(f"测试4 - 递推验证 (N={n4}): {test4}")
print(f"  _sum_tdx:  {r4_tdx}")
print(f"  手动递推:  {manual_sum}")
print(f"  最大差异: {np.max(np.abs(r4_tdx - manual_sum)):.10f}")

print("\n" + "=" * 70)
print("结论")
print("=" * 70)
