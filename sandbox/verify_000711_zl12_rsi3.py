#!/usr/bin/env python3
"""
验证000711 min60 zl12和rsi3
用完整raw数据手动计算，对比factor缓存
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx.rolling_ops import tdx_sum
from core.tdx_recursive import tdx_sma, tdx_ref

# ============================================================
# 读取000711 min60完整raw数据
# ============================================================
df_raw = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")

print(f"000711 min60 raw数据: {len(df_raw)} 行")
print(f"日期范围: {df_raw['datetime'][0]} ~ {df_raw['datetime'][-1]}")

high = df_raw['high'].to_numpy().astype(np.float64)
low = df_raw['low'].to_numpy().astype(np.float64)
close = df_raw['close'].to_numpy().astype(np.float64)
open_arr = df_raw['open'].to_numpy().astype(np.float64)
amount = df_raw['amount'].to_numpy().astype(np.float64)  # 万元
len_arr = len(close)

# ============================================================
# 手动计算ZL12
# ============================================================
print("\n" + "=" * 70)
print("手动计算ZL12")
print("=" * 70)

# ZLCC核心计算
dt_arr = np.zeros(len_arr)
for i in range(len_arr):
    h, l, c, o, a = high[i], low[i], close[i], open_arr[i], amount[i]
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

zl12_manual = tdx_sum(dt_arr, 250)

# ============================================================
# 手动计算RSI3 (周期24)
# ============================================================
print("\n" + "=" * 70)
print("手动计算RSI3")
print("=" * 70)

ref_close = tdx_ref(close, 1)
delta = close - ref_close
gain = np.where(delta > 0, delta, 0.0)
loss = np.where(delta < 0, -delta, 0.0)

avg_gain24 = tdx_sma(gain, 24, 1)
avg_loss24 = tdx_sma(loss, 24, 1)
rsi3_manual = 100 * avg_gain24 / (avg_gain24 + avg_loss24 + 1e-10)

# ============================================================
# 读取factor缓存
# ============================================================
df_factor = pl.scan_parquet('/home/falltree/zt-lab/storage/factors/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")

print(f"\nFactor缓存: {len(df_factor)} 行")

zl12_factor = df_factor['zl12'].to_numpy()
rsi3_factor = df_factor['rsi3'].to_numpy() if 'rsi3' in df_factor.columns else None

# ============================================================
# 对比最后10个时间点
# ============================================================
print("\n" + "=" * 70)
print("最后10个时间点 ZL12对比")
print("=" * 70)

for i in range(len_arr - 10, len_arr):
    m_val = zl12_manual[i]
    f_val = zl12_factor[i]
    m_str = f"{m_val:.2f}" if not np.isnan(m_val) else "NaN"
    f_str = f"{f_val:.2f}" if not np.isnan(f_val) else "NaN"
    diff = abs(m_val - f_val) if not np.isnan(m_val) and not np.isnan(f_val) else float('inf')
    match = "✓" if diff < 0.01 else "✗"
    print(f"  {df_raw['datetime'][i]}: 手动={m_str:>12s}, 缓存={f_str:>12s}, 差异={diff:.4f} {match}")

print("\n" + "=" * 70)
print("最后10个时间点 RSI3对比")
print("=" * 70)

if rsi3_factor is not None:
    for i in range(len_arr - 10, len_arr):
        m_val = rsi3_manual[i]
        f_val = rsi3_factor[i]
        m_str = f"{m_val:.2f}" if not np.isnan(m_val) else "NaN"
        f_str = f"{f_val:.2f}" if not np.isnan(f_val) else "NaN"
        diff = abs(m_val - f_val) if not np.isnan(m_val) and not np.isnan(f_val) else float('inf')
        match = "✓" if diff < 0.1 else "✗"
        print(f"  {df_raw['datetime'][i]}: 手动={m_str:>6s}, 缓存={f_str:>6s}, 差异={diff:.4f} {match}")
else:
    print("  factor缓存中无rsi3列")

# ============================================================
# 统计整体差异
# ============================================================
print("\n" + "=" * 70)
print("整体差异统计")
print("=" * 70)

# ZL12
zl12_max_diff = 0.0
zl12_mismatch = 0
zl12_total = 0
for i in range(len_arr):
    m_val = zl12_manual[i]
    f_val = zl12_factor[i]
    if not np.isnan(m_val) and not np.isnan(f_val):
        diff = abs(m_val - f_val)
        zl12_max_diff = max(zl12_max_diff, diff)
        zl12_total += 1
        if diff > 1.0:
            zl12_mismatch += 1

print(f"  ZL12: 对比{zl12_total}个, 最大差异={zl12_max_diff:.4f}, 不匹配(>1.0)={zl12_mismatch}")

# RSI3
if rsi3_factor is not None:
    rsi3_max_diff = 0.0
    rsi3_mismatch = 0
    rsi3_total = 0
    for i in range(len_arr):
        m_val = rsi3_manual[i]
        f_val = rsi3_factor[i]
        if not np.isnan(m_val) and not np.isnan(f_val):
            diff = abs(m_val - f_val)
            rsi3_max_diff = max(rsi3_max_diff, diff)
            rsi3_total += 1
            if diff > 0.5:
                rsi3_mismatch += 1

    print(f"  RSI3: 对比{rsi3_total}个, 最大差异={rsi3_max_diff:.4f}, 不匹配(>0.5)={rsi3_mismatch}")

    # 找出RSI3不匹配的位置
    if rsi3_mismatch > 0:
        print(f"\n  RSI3不匹配位置（最后20个）:")
        count = 0
        for i in range(len_arr):
            m_val = rsi3_manual[i]
            f_val = rsi3_factor[i]
            if not np.isnan(m_val) and not np.isnan(f_val):
                diff = abs(m_val - f_val)
                if diff > 0.5:
                    count += 1
                    if count > rsi3_mismatch - 20:
                        print(f"    Day {i} ({df_raw['datetime'][i]}): 手动={m_val:.4f}, 缓存={f_val:.4f}, 差异={diff:.4f}")
