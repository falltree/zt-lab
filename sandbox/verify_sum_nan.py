#!/usr/bin/env python3
"""
验证SUM函数的NaN处理差异
递推式NaN当0 vs 跳过NaN求和

关键场景：中间有NaN时
例如 arr = [10, 20, NaN, 30, 40, 50], N=4
- 递推式NaN当0:
  Day0: 10
  Day1: 10+20=30
  Day2: 10+20+0=30 (NaN当0)
  Day3: 10+20+0+30=60 (NaN当0, 但Day3时窗口4: 20+0+30+40... 不对)
  
  实际递推：
  Day0: s=10, out=10
  Day1: s=10+20=30, out=30
  Day2: s=30+0=30 (NaN当0加), out=30
  Day3: s=30+30=60, out=60 (i=3 < N=4, 不减)
  Day4: s=60+40=100, i>=4, s-=arr[0]=10, s=90, out=90
  Day5: s=90+50=140, i>=4, s-=arr[1]=20, s=120, out=120
  
- 跳过NaN求和:
  Day0: 10
  Day1: 10+20=30
  Day2: 10+20=30 (跳过NaN)
  Day3: 10+20+30=60 (跳过NaN, 3个有效值)
  Day4: 20+30+40=90 (跳过NaN, 3个有效值) ← 差异！
  Day5: 30+40+50=120 (4个有效值) ← 差异！

Day4差异：
  递推式: s=60+40-10=90, 窗口=[20,0,30,40], 有效值和=90
  跳过NaN: 窗口=[20,NaN,30,40], 跳过NaN求和=90
  结果一样！

Day5差异：
  递推式: s=90+50-20=120, 窗口=[0,30,40,50], 有效值和=120
  跳过NaN: 窗口=[NaN,30,40,50], 跳过NaN求和=120
  结果一样！

等等，两种方式结果一样？让我更仔细地分析...

实际上差异在于：递推式中，当arr[i-N]是NaN时，不减去任何值（因为加的时候是0）。
而跳过NaN方式中，窗口内NaN不参与计算。

关键差异场景：当NaN出现在窗口边界时
"""
import numpy as np

def sum_recursive_nan0(arr, n):
    """递推式SUM - NaN当0"""
    out = np.zeros(len(arr))
    s = 0.0
    for i in range(len(arr)):
        x = arr[i] if not np.isnan(arr[i]) else 0.0
        s += x
        if i >= n:
            x_old = arr[i - n] if not np.isnan(arr[i - n]) else 0.0
            s -= x_old
        out[i] = s
    return out

def sum_skip_nan(arr, n):
    """跳过NaN求和 - 当前_sum_tdx实现"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(len(arr)):
        if i < n - 1:
            sum_val = 0.0
            for j in range(i + 1):
                if not np.isnan(arr[j]):
                    sum_val += arr[j]
            result[i] = sum_val
        else:
            sum_val = 0.0
            for j in range(n):
                val = arr[i - n + 1 + j]
                if not np.isnan(val):
                    sum_val += val
            result[i] = sum_val
    return result

# 测试1: 中间有NaN
print("=" * 80)
print("测试1: 中间有NaN")
print("=" * 80)
arr1 = np.array([10.0, 20.0, np.nan, 30.0, 40.0, 50.0, 60.0, 70.0])
n1 = 4
r1_rec = sum_recursive_nan0(arr1, n1)
r1_skip = sum_skip_nan(arr1, n1)

print(f"输入: {arr1}, N={n1}")
for i in range(len(arr1)):
    rec_str = f"{r1_rec[i]:.1f}"
    skip_str = f"{r1_skip[i]:.1f}" if not np.isnan(r1_skip[i]) else "NaN"
    diff = abs(r1_rec[i] - r1_skip[i]) if not np.isnan(r1_skip[i]) else float('inf')
    marker = " ← 差异!" if diff > 0.001 else ""
    print(f"  i={i}: 递推={rec_str:>6s}, 跳过NaN={skip_str:>6s}, 差异={diff:.4f}{marker}")

# 测试2: 首位NaN (DMI中TR[0]=NaN的场景)
print("\n" + "=" * 80)
print("测试2: 首位NaN (模拟DMI中TR)")
print("=" * 80)
arr2 = np.array([np.nan, 5.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 1.0, 9.0,
                 3.0, 5.0, 7.0, 2.0, 8.0, 4.0, 6.0, 1.0])
n2 = 5
r2_rec = sum_recursive_nan0(arr2, n2)
r2_skip = sum_skip_nan(arr2, n2)

print(f"输入: 首位NaN, N={n2}")
for i in range(len(arr2)):
    rec_str = f"{r2_rec[i]:.1f}"
    skip_str = f"{r2_skip[i]:.1f}" if not np.isnan(r2_skip[i]) else "NaN"
    diff = abs(r2_rec[i] - r2_skip[i]) if not np.isnan(r2_skip[i]) else float('inf')
    marker = " ← 差异!" if diff > 0.001 else ""
    print(f"  i={i}: 递推={rec_str:>6s}, 跳过NaN={skip_str:>6s}, 差异={diff:.4f}{marker}")

# 测试3: 多个NaN
print("\n" + "=" * 80)
print("测试3: 多个NaN")
print("=" * 80)
arr3 = np.array([10.0, np.nan, 30.0, np.nan, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
n3 = 4
r3_rec = sum_recursive_nan0(arr3, n3)
r3_skip = sum_skip_nan(arr3, n3)

print(f"输入: {arr3}, N={n3}")
for i in range(len(arr3)):
    rec_str = f"{r3_rec[i]:.1f}"
    skip_str = f"{r3_skip[i]:.1f}" if not np.isnan(r3_skip[i]) else "NaN"
    diff = abs(r3_rec[i] - r3_skip[i]) if not np.isnan(r3_skip[i]) else float('inf')
    marker = " ← 差异!" if diff > 0.001 else ""
    print(f"  i={i}: 递推={rec_str:>6s}, 跳过NaN={skip_str:>6s}, 差异={diff:.4f}{marker}")

# 测试4: 用000711实际TR数据
print("\n" + "=" * 80)
print("测试4: 000711 min60 实际TR数据 (N=14)")
print("=" * 80)

import polars as pl
df_raw = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")

high = df_raw['high'].to_numpy().astype(np.float64)
low = df_raw['low'].to_numpy().astype(np.float64)
close = df_raw['close'].to_numpy().astype(np.float64)
L = len(close)

# 计算TR
tr = np.full(L, np.nan)
for i in range(1, L):
    tr[i] = max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))

# 两种SUM
tr_sum_rec = sum_recursive_nan0(tr, 14)
tr_sum_skip = sum_skip_nan(tr, 14)

# 找差异
max_diff = 0.0
diff_count = 0
for i in range(L):
    if not np.isnan(tr_sum_skip[i]):
        diff = abs(tr_sum_rec[i] - tr_sum_skip[i])
        max_diff = max(max_diff, diff)
        if diff > 0.001:
            diff_count += 1

print(f"  总行数: {L}")
print(f"  最大差异: {max_diff:.10f}")
print(f"  差异数(>0.001): {diff_count}")

if diff_count > 0:
    print(f"\n  前10个差异位置:")
    count = 0
    for i in range(L):
        if not np.isnan(tr_sum_skip[i]):
            diff = abs(tr_sum_rec[i] - tr_sum_skip[i])
            if diff > 0.001:
                count += 1
                if count <= 10:
                    print(f"    Day {i}: 递推={tr_sum_rec[i]:.4f}, 跳过={tr_sum_skip[i]:.4f}, 差异={diff:.6f}")

# 用两种SUM计算ADX
dmp_raw = np.zeros(L)
dmm_raw = np.zeros(L)
for i in range(1, L):
    hd = high[i] - high[i-1]
    ld = low[i-1] - low[i]
    if hd > 0 and hd > ld:
        dmp_raw[i] = hd
    if ld > 0 and ld > hd:
        dmm_raw[i] = ld

# 递推式
mtr_rec = sum_recursive_nan0(tr, 14)
dmp_rec = sum_recursive_nan0(dmp_raw, 14)
dmm_rec = sum_recursive_nan0(dmm_raw, 14)

pdi_rec = np.where(mtr_rec != 0, dmp_rec * 100 / mtr_rec, np.nan)
mdi_rec = np.where(mtr_rec != 0, dmm_rec * 100 / mtr_rec, np.nan)

dx_rec = np.full(L, np.nan)
for i in range(L):
    if not np.isnan(pdi_rec[i]) and not np.isnan(mdi_rec[i]):
        s = pdi_rec[i] + mdi_rec[i]
        if s != 0:
            dx_rec[i] = abs(pdi_rec[i] - mdi_rec[i]) / s * 100

# MA用当前实现
def ma_tdx(arr, n):
    out = np.full(len(arr), np.nan)
    for i in range(n - 1, len(arr)):
        valid = True
        s = 0.0
        for j in range(i - n + 1, i + 1):
            if np.isnan(arr[j]):
                valid = False
                break
            s += arr[j]
        if valid:
            out[i] = s / n
    return out

adx_rec = ma_tdx(dx_rec, 6)

# 跳过NaN式
mtr_skip = sum_skip_nan(tr, 14)
dmp_skip = sum_skip_nan(dmp_raw, 14)
dmm_skip = sum_skip_nan(dmm_raw, 14)

pdi_skip = np.where(mtr_skip != 0, dmp_skip * 100 / mtr_skip, np.nan)
mdi_skip = np.where(mtr_skip != 0, dmm_skip * 100 / mtr_skip, np.nan)

dx_skip = np.full(L, np.nan)
for i in range(L):
    if not np.isnan(pdi_skip[i]) and not np.isnan(mdi_skip[i]):
        s = pdi_skip[i] + mdi_skip[i]
        if s != 0:
            dx_skip[i] = abs(pdi_skip[i] - mdi_skip[i]) / s * 100

adx_skip = ma_tdx(dx_skip, 6)

# 对比ADX
print(f"\n  ADX对比 (递推SUM vs 跳过NaN SUM):")
max_adx_diff = 0.0
adx_diff_count = 0
for i in range(L):
    if not np.isnan(adx_rec[i]) and not np.isnan(adx_skip[i]):
        diff = abs(adx_rec[i] - adx_skip[i])
        max_adx_diff = max(max_adx_diff, diff)
        if diff > 0.01:
            adx_diff_count += 1

print(f"  ADX最大差异: {max_adx_diff:.6f}")
print(f"  ADX差异数(>0.01): {adx_diff_count}")

# 最后5个ADX值
print(f"\n  最后5个ADX值:")
for i in range(L - 5, L):
    rec_str = f"{adx_rec[i]:.2f}" if not np.isnan(adx_rec[i]) else "NaN"
    skip_str = f"{adx_skip[i]:.2f}" if not np.isnan(adx_skip[i]) else "NaN"
    print(f"    Day {i}: 递推={rec_str}, 跳过={skip_str}")
