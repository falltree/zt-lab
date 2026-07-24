#!/usr/bin/env python3
"""
用通达信原始公式纯手动计算RSI3，不依赖任何tdx模块
对比factor缓存，找出差异根因

通达信RSI公式：
LC := REF(CLOSE,1);
RSI:SMA(MAX(CLOSE-LC,0),N,1)/SMA(ABS(CLOSE-LC),N,1)*100;

通达信SMA(X,N,M)递推公式：
Y[0] = X[0]  (第一个值就是自身)
Y[i] = (M*X[i] + (N-M)*Y[i-1]) / N  (后续递推)

注意：通达信SMA是从第一个有效值就开始递推的！
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl

# ============================================================
# 纯手动实现通达信SMA（不依赖任何tdx模块）
# ============================================================
def sma_tongdaxin(arr, n, m=1):
    """
    通达信SMA原始实现
    - 第一个有效值：Y = X
    - 后续：Y = (M*X + (N-M)*Y') / N
    - NaN处理：当前X为NaN时继承前值
    """
    out = np.full(len(arr), np.nan)
    
    # 找第一个有效值
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    
    if first_valid == -1:
        return out
    
    # 第一个有效值 = 自身
    out[first_valid] = arr[first_valid]
    
    # 递推
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            # NaN时继承前值
            if not np.isnan(out[i - 1]):
                out[i] = out[i - 1]
        else:
            if np.isnan(out[i - 1]):
                # 前值是NaN，当前值作为新起点
                out[i] = arr[i]
            else:
                # 递推公式
                out[i] = (m * arr[i] + (n - m) * out[i - 1]) / n
    
    return out


def sma_tongdaxin_v2(arr, n, m=1):
    """
    通达信SMA另一种理解：前N个值做简单平均初始化
    这是当前tdx_sma的实现方式
    """
    out = np.full(len(arr), np.nan)
    
    # 找第一个连续n个有效值的位置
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
    
    # 初始化：前n个的简单平均
    s = 0.0
    for j in range(n):
        s += arr[first_valid - j]
    out[first_valid] = s / n
    
    # 后续递推
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            if not np.isnan(out[i - 1]):
                out[i] = out[i - 1]
        elif not np.isnan(out[i - 1]):
            out[i] = (m * arr[i] + (n - m) * out[i - 1]) / n
    
    return out


# ============================================================
# 读取000711 min60 raw数据
# ============================================================
df_raw = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")

close = df_raw['close'].to_numpy().astype(np.float64)
len_arr = len(close)

# ============================================================
# 手动计算RSI3 (周期24) - 两种SMA实现
# ============================================================
# REF(CLOSE,1)
ref_close = np.full(len_arr, np.nan)
for i in range(1, len_arr):
    ref_close[i] = close[i - 1]

delta = close - ref_close  # 涨跌
gain = np.where(delta > 0, delta, 0.0)   # 上涨
loss = np.where(delta < 0, -delta, 0.0)  # 下跌（取正）

# 方法1: 通达信原始SMA（从第一个有效值开始递推）
avg_gain_v1 = sma_tongdaxin(gain, 24, 1)
avg_loss_v1 = sma_tongdaxin(loss, 24, 1)
rsi3_v1 = 100 * avg_gain_v1 / (avg_gain_v1 + avg_loss_v1 + 1e-10)

# 方法2: 当前tdx_sma实现（前N个简单平均初始化）
avg_gain_v2 = sma_tongdaxin_v2(gain, 24, 1)
avg_loss_v2 = sma_tongdaxin_v2(loss, 24, 1)
rsi3_v2 = 100 * avg_gain_v2 / (avg_gain_v2 + avg_loss_v2 + 1e-10)

# ============================================================
# 读取factor缓存
# ============================================================
df_factor = pl.scan_parquet('/home/falltree/zt-lab/storage/factors/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")
rsi3_factor = df_factor['rsi3'].to_numpy()

# ============================================================
# 对比前50个和最后10个
# ============================================================
print("=" * 90)
print("RSI3对比: 通达信原始SMA vs 当前tdx_sma vs factor缓存")
print("=" * 90)
print(f"{'Day':>4s} {'datetime':>22s} {'V1(原始)':>10s} {'V2(当前)':>10s} {'缓存':>10s} {'V1-缓存':>8s} {'V2-缓存':>8s}")
print("-" * 90)

# 前50个
for i in range(min(50, len_arr)):
    v1_str = f"{rsi3_v1[i]:.2f}" if not np.isnan(rsi3_v1[i]) else "NaN"
    v2_str = f"{rsi3_v2[i]:.2f}" if not np.isnan(rsi3_v2[i]) else "NaN"
    f_str = f"{rsi3_factor[i]:.2f}" if not np.isnan(rsi3_factor[i]) else "NaN"
    
    d1 = abs(rsi3_v1[i] - rsi3_factor[i]) if not np.isnan(rsi3_v1[i]) and not np.isnan(rsi3_factor[i]) else float('inf')
    d2 = abs(rsi3_v2[i] - rsi3_factor[i]) if not np.isnan(rsi3_v2[i]) and not np.isnan(rsi3_factor[i]) else float('inf')
    
    d1_str = f"{d1:.2f}" if d1 < 100 else "inf"
    d2_str = f"{d2:.2f}" if d2 < 100 else "inf"
    
    marker = ""
    if d1 < d2 and d1 < 0.5:
        marker = " ← V1更接近"
    elif d2 < d1 and d2 < 0.5:
        marker = " ← V2更接近"
    
    print(f"{i:4d} {str(df_raw['datetime'][i]):>22s} {v1_str:>10s} {v2_str:>10s} {f_str:>10s} {d1_str:>8s} {d2_str:>8s}{marker}")

# 最后10个
print("  ...")
for i in range(len_arr - 10, len_arr):
    v1_str = f"{rsi3_v1[i]:.2f}" if not np.isnan(rsi3_v1[i]) else "NaN"
    v2_str = f"{rsi3_v2[i]:.2f}" if not np.isnan(rsi3_v2[i]) else "NaN"
    f_str = f"{rsi3_factor[i]:.2f}" if not np.isnan(rsi3_factor[i]) else "NaN"
    
    d1 = abs(rsi3_v1[i] - rsi3_factor[i]) if not np.isnan(rsi3_v1[i]) and not np.isnan(rsi3_factor[i]) else float('inf')
    d2 = abs(rsi3_v2[i] - rsi3_factor[i]) if not np.isnan(rsi3_v2[i]) and not np.isnan(rsi3_factor[i]) else float('inf')
    
    d1_str = f"{d1:.2f}" if d1 < 100 else "inf"
    d2_str = f"{d2:.2f}" if d2 < 100 else "inf"
    
    print(f"{i:4d} {str(df_raw['datetime'][i]):>22s} {v1_str:>10s} {v2_str:>10s} {f_str:>10s} {d1_str:>8s} {d2_str:>8s}")

# ============================================================
# 统计
# ============================================================
print("\n" + "=" * 90)
print("统计对比")
print("=" * 90)

for name, rsi3_arr in [("V1(原始SMA)", rsi3_v1), ("V2(当前tdx_sma)", rsi3_v2)]:
    max_diff = 0.0
    mismatch = 0
    total = 0
    for i in range(len_arr):
        m = rsi3_arr[i]
        f = rsi3_factor[i]
        if not np.isnan(m) and not np.isnan(f):
            diff = abs(m - f)
            max_diff = max(max_diff, diff)
            total += 1
            if diff > 0.5:
                mismatch += 1
    print(f"  {name}: 对比{total}个, 最大差异={max_diff:.4f}, 不匹配(>0.5)={mismatch}")

# ============================================================
# 也验证ZL12 - 用通达信原始SUM
# ============================================================
print("\n" + "=" * 90)
print("ZL12验证 - 用通达信原始SUM公式")
print("=" * 90)

# 通达信SUM(X,N) = 递推式累计
# SUM[i] = SUM[i-1] + X[i] - X[i-N] (当i>=N)
# SUM[i] = SUM[i-1] + X[i]           (当i<N)
# NaN当作0处理（通达信递推式中NaN=0）
def sum_tongdaxin(arr, n):
    """通达信SUM递推实现 - NaN当0"""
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

# ZLCC核心计算
high = df_raw['high'].to_numpy().astype(np.float64)
low = df_raw['low'].to_numpy().astype(np.float64)
open_a = df_raw['open'].to_numpy().astype(np.float64)
amount = df_raw['amount'].to_numpy().astype(np.float64)  # 万元

dt_arr = np.zeros(len_arr)
for i in range(len_arr):
    h, l, c, o, a = high[i], low[i], close[i], open_a[i], amount[i]
    if h == l:
        qj0 = a / 4.0
    else:
        qj0 = a / (h - l)
    jj = (h + l + c) / 3.0
    min_oc = min(o, c)
    max_oc = max(o, c)
    buy1 = qj0 * (min_oc - l)
    buy2 = qj0 * (jj - min_oc)
    sell1 = qj0 * (max_oc - jj)
    sell2 = qj0 * (h - max_oc)
    dt_arr[i] = (buy1 + buy2) - (sell1 + sell2)

zl12_tdx = sum_tongdaxin(dt_arr, 250)
zl12_factor = df_factor['zl12'].to_numpy()

# 对比
print("最后10个ZL12对比 (通达信SUM递推 vs factor缓存):")
for i in range(len_arr - 10, len_arr):
    m_val = zl12_tdx[i]
    f_val = zl12_factor[i]
    diff = abs(m_val - f_val) if not np.isnan(f_val) else float('inf')
    match = "✓" if diff < 1.0 else "✗"
    print(f"  {df_raw['datetime'][i]}: 递推SUM={m_val:.2f}, 缓存={f_val:.2f}, 差异={diff:.2f} {match}")

# 整体统计
zl12_max_diff = 0.0
zl12_mismatch = 0
for i in range(len_arr):
    f_val = zl12_factor[i]
    if not np.isnan(f_val):
        diff = abs(zl12_tdx[i] - f_val)
        zl12_max_diff = max(zl12_max_diff, diff)
        if diff > 1.0:
            zl12_mismatch += 1
print(f"\n  ZL12整体: 最大差异={zl12_max_diff:.4f}, 不匹配(>1.0)={zl12_mismatch}")
