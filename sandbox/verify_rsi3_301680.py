#!/usr/bin/env python3
"""
用301680新股验证RSI3 - 因为新股数据短，容易手动验证
通达信RSI(C,24) - 用两种SMA实现方式计算
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl

# ============================================================
# 读取301680通达信原始日线文件
# ============================================================
filepath = '/home/falltree/tdxraw/daily/SZ#301680.txt'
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
                'close': float(parts[4]),
            })

df = pl.DataFrame(rows).sort('date')
close = np.array([r['close'] for r in rows], dtype=np.float64)
len_arr = len(close)

print(f"301680 数据: {len_arr} 行")

# ============================================================
# 两种SMA实现
# ============================================================
def sma_v1(arr, n, m=1):
    """V1: 从第一个有效值开始递推 (Y[0]=X[0])"""
    out = np.full(len(arr), np.nan)
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    if first_valid == -1:
        return out
    out[first_valid] = arr[first_valid]
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            if not np.isnan(out[i - 1]):
                out[i] = out[i - 1]
        else:
            if np.isnan(out[i - 1]):
                out[i] = arr[i]
            else:
                out[i] = (m * arr[i] + (n - m) * out[i - 1]) / n
    return out

def sma_v2(arr, n, m=1):
    """V2: 前N个简单平均初始化 (当前tdx_sma实现)"""
    out = np.full(len(arr), np.nan)
    first_valid = -1
    for i in range(n - 1, len(arr)):
        valid = True
        for j in range(n):
            if np.isnan(arr[i - j]):
                valid = False
                break
        if valid:
            first_valid = i
            break
    if first_valid == -1:
        return out
    s = 0.0
    for j in range(n):
        s += arr[first_valid - j]
    out[first_valid] = s / n
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            if not np.isnan(out[i - 1]):
                out[i] = out[i - 1]
        elif not np.isnan(out[i - 1]):
            out[i] = (m * arr[i] + (n - m) * out[i - 1]) / n
    return out

# ============================================================
# 计算RSI3 (周期24)
# ============================================================
ref_close = np.full(len_arr, np.nan)
for i in range(1, len_arr):
    ref_close[i] = close[i - 1]

delta = close - ref_close
gain = np.where(delta > 0, delta, 0.0)
loss = np.where(delta < 0, -delta, 0.0)

# V1
avg_gain_v1 = sma_v1(gain, 24, 1)
avg_loss_v1 = sma_v1(loss, 24, 1)
rsi3_v1 = 100 * avg_gain_v1 / (avg_gain_v1 + avg_loss_v1 + 1e-10)

# V2
avg_gain_v2 = sma_v2(gain, 24, 1)
avg_loss_v2 = sma_v2(loss, 24, 1)
rsi3_v2 = 100 * avg_gain_v2 / (avg_loss_v2 + avg_loss_v2 + 1e-10)

# ============================================================
# 打印所有RSI3值
# ============================================================
print("\n" + "=" * 90)
print("301680 RSI3(C,24) - 两种SMA实现对比")
print("=" * 90)
print(f"{'Day':>4s} {'日期':>12s} {'Close':>8s} {'V1(原始)':>10s} {'V2(前N平均)':>12s}")
print("-" * 90)

for i in range(len_arr):
    v1_str = f"{rsi3_v1[i]:.2f}" if not np.isnan(rsi3_v1[i]) else "NaN"
    v2_str = f"{rsi3_v2[i]:.2f}" if not np.isnan(rsi3_v2[i]) else "NaN"
    print(f"{i:4d} {df['date'][i]:>12s} {close[i]:>8.2f} {v1_str:>10s} {v2_str:>12s}")

print(f"""
说明:
  V1: SMA从第一个有效值开始递推 (Y[0]=X[0], Y[i]=(X[i]+(N-1)*Y[i-1])/N)
  V2: SMA前N个简单平均初始化 (当前tdx_sma实现)

请对比通达信软件中301680的RSI3值，确认哪种实现正确。
""")
