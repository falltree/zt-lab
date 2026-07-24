#!/usr/bin/env python3
"""
验证通达信MA在窗口不足N时的行为
用301680新股（数据短）验证

通达信MA(X,N)语义：
- 窗口不足N天时：用已有数据平均 (min_periods=1)
- 窗口达到N天后：简单移动平均
- 窗口内有NaN时：通达信跳过NaN，用有效值平均

验证方法：用301680的close数据，手动计算MA(C,14)
"""
import numpy as np
import polars as pl

# 读取301680通达信源数据
filepath = '/home/falltree/tdxraw/daily/SZ#301680.txt'
rows = []
with open(filepath, 'r', encoding='gbk') as f:
    lines = f.readlines()
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) >= 7:
            rows.append({
                'date': parts[0].strip(),
                'close': float(parts[4]),
            })

df = pl.DataFrame(rows).sort('date')
close = np.array([r['close'] for r in rows], dtype=np.float64)
L = len(close)

print(f"301680 数据: {L} 行")
print(f"Close前5天: {close[:5]}")

# ============================================================
# 通达信MA(X,N) - 窗口不足N时用已有数据平均
# ============================================================
def ma_tdx_v1(arr, n):
    """V1: 窗口不足N时用已有数据平均 (min_periods=1)"""
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            out[i] = np.mean(valid)
    return out

# 当前实现：窗口内必须全部有效才计算
def ma_tdx_v2(arr, n):
    """V2: 窗口内必须全部有效才计算 (当前实现)"""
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

# ============================================================
# 计算MA(C,14) 两种方式
# ============================================================
ma14_v1 = ma_tdx_v1(close, 14)
ma14_v2 = ma_tdx_v2(close, 14)

print("\n" + "=" * 80)
print("MA(CLOSE,14) 两种实现对比")
print("=" * 80)
print(f"{'Day':>4s} {'日期':>12s} {'Close':>8s} {'V1(min1)':>10s} {'V2(全有效)':>10s}")
print("-" * 80)

for i in range(min(20, L)):
    v1_str = f"{ma14_v1[i]:.2f}" if not np.isnan(ma14_v1[i]) else "NaN"
    v2_str = f"{ma14_v2[i]:.2f}" if not np.isnan(ma14_v2[i]) else "NaN"
    print(f"{i:4d} {df['date'][i]:>12s} {close[i]:>8.2f} {v1_str:>10s} {v2_str:>10s}")

# ============================================================
# 关键问题：DMI中ADX=MA(DX,6)，DX从第2天就有值
# 如果MA用V1(min_periods=1)，ADX从第2天就有值
# 如果MA用V2(全有效)，ADX从第7天才有值
# 通达信显示的ADX是从哪天开始的？
# ============================================================
print("\n" + "=" * 80)
print("关键验证：ADX中MA(DX,6)的行为")
print("=" * 80)

# 用301680数据计算DMI
high_arr = np.array([float(line.strip().split('\t')[2]) for line in open(filepath, 'r', encoding='gbk').readlines()[2:] if line.strip()], dtype=np.float64)
low_arr = np.array([float(line.strip().split('\t')[3]) for line in open(filepath, 'r', encoding='gbk').readlines()[2:] if line.strip()], dtype=np.float64)

# TR, HD, LD
tr = np.full(L, np.nan)
hd = np.full(L, np.nan)
ld = np.full(L, np.nan)
for i in range(1, L):
    tr[i] = max(high_arr[i]-low_arr[i], abs(high_arr[i]-close[i-1]), abs(low_arr[i]-close[i-1]))
    hd[i] = high_arr[i] - high_arr[i-1]
    ld[i] = low_arr[i-1] - low_arr[i]

dmp_raw = np.where((hd > 0) & (hd > ld), hd, 0.0)
dmm_raw = np.where((ld > 0) & (ld > hd), ld, 0.0)

# SUM递推
def sum_tdx(arr, n):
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

mtr = sum_tdx(tr, 14)
dmp = sum_tdx(dmp_raw, 14)
dmm = sum_tdx(dmm_raw, 14)

pdi = np.where(mtr != 0, dmp * 100 / mtr, np.nan)
mdi = np.where(mtr != 0, dmm * 100 / mtr, np.nan)

dx = np.full(L, np.nan)
for i in range(L):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        s = pdi[i] + mdi[i]
        if s != 0:
            dx[i] = abs(pdi[i] - mdi[i]) / s * 100

# ADX = MA(DX, 6) 两种方式
adx_v1 = ma_tdx_v1(dx, 6)  # min_periods=1
adx_v2 = ma_tdx_v2(dx, 6)  # 全有效

print(f"\nADX(DX,6) 对比 (301680, 通达信预期Day6=66.57):")
for i in range(min(10, L)):
    v1_str = f"{adx_v1[i]:.2f}" if not np.isnan(adx_v1[i]) else "NaN"
    v2_str = f"{adx_v2[i]:.2f}" if not np.isnan(adx_v2[i]) else "NaN"
    dx_str = f"{dx[i]:.2f}" if not np.isnan(dx[i]) else "NaN"
    print(f"  Day {i}: DX={dx_str:>6s}, ADX_V1={v1_str:>6s}, ADX_V2={v2_str:>6s}")

# ============================================================
# 验证SUM的NaN处理：递推式NaN当0 vs 跳过NaN
# ============================================================
print("\n" + "=" * 80)
print("SUM NaN处理验证")
print("=" * 80)

# 模拟TR数组（第0个是NaN）
test_tr = tr[:20].copy()
print(f"TR前20天: {[f'{v:.2f}' if not np.isnan(v) else 'NaN' for v in test_tr]}")

# 递推式NaN当0
sum_nan0 = np.zeros(20)
s = 0.0
for i in range(20):
    x = test_tr[i] if not np.isnan(test_tr[i]) else 0.0
    s += x
    if i >= 14:
        x_old = test_tr[i-14] if not np.isnan(test_tr[i-14]) else 0.0
        s -= x_old
    sum_nan0[i] = s

# 跳过NaN
sum_skip = np.zeros(20)
for i in range(20):
    if i < 13:
        start = 0
    else:
        start = i - 13
    s = 0.0
    for j in range(start, i+1):
        if not np.isnan(test_tr[j]):
            s += test_tr[j]
    sum_skip[i] = s

print(f"\nSUM(TR,14) 前20天:")
for i in range(20):
    print(f"  Day {i}: NaN当0={sum_nan0[i]:.2f}, 跳过NaN={sum_skip[i]:.2f}, 差异={abs(sum_nan0[i]-sum_skip[i]):.4f}")
