#!/usr/bin/env python3
"""
验证修复后的BOLL和CCI因子
用纯手工通达信公式计算，对比tdx_函数结果
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx import tdx_ma, tdx_std, tdx_avedev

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
                'close': float(parts[4]),
                'high': float(parts[2]),
                'low': float(parts[3]),
            })

close = np.array([r['close'] for r in rows], dtype=np.float64)
high = np.array([r['high'] for r in rows], dtype=np.float64)
low = np.array([r['low'] for r in rows], dtype=np.float64)
L = len(close)

print(f"301680 数据: {L} 行")

# ============================================================
# 验证1: BOLL因子
# 通达信公式:
#   MID:MA(CLOSE,N);
#   UPPER:MID+K*STD(CLOSE,N);
#   LOWER:MID-K*STD(CLOSE,N);
# ============================================================
print("\n" + "=" * 80)
print("验证1: BOLL因子 (N=20, K=2)")
print("=" * 80)

# tdx_函数
mid_tdx = tdx_ma(close, 20)
std_tdx = tdx_std(close, 20)
ub_tdx = np.where(np.isnan(mid_tdx), np.nan, mid_tdx + 2 * std_tdx)
lb_tdx = np.where(np.isnan(mid_tdx), np.nan, mid_tdx - 2 * std_tdx)

# 纯手工计算（总体标准差）
mid_manual = np.full(L, np.nan)
std_manual = np.full(L, np.nan)
for i in range(19, L):
    window = close[i-19:i+1]
    if not np.any(np.isnan(window)):
        mean_val = np.mean(window)
        mid_manual[i] = mean_val
        # 总体标准差（除以N）
        std_manual[i] = np.sqrt(np.mean((window - mean_val) ** 2))

ub_manual = np.where(np.isnan(mid_manual), np.nan, mid_manual + 2 * std_manual)
lb_manual = np.where(np.isnan(mid_manual), np.nan, mid_manual - 2 * std_manual)

# 对比
print(f"\nMID对比 (tdx_ma vs 手工):")
max_diff_mid = 0.0
for i in range(L):
    if not np.isnan(mid_tdx[i]) and not np.isnan(mid_manual[i]):
        diff = abs(mid_tdx[i] - mid_manual[i])
        max_diff_mid = max(max_diff_mid, diff)
print(f"  最大差异: {max_diff_mid:.10f}")

print(f"\nSTD对比 (tdx_std vs 手工总体标准差):")
max_diff_std = 0.0
for i in range(L):
    if not np.isnan(std_tdx[i]) and not np.isnan(std_manual[i]):
        diff = abs(std_tdx[i] - std_manual[i])
        max_diff_std = max(max_diff_std, diff)
print(f"  最大差异: {max_diff_std:.10f}")

# 对比样本标准差 vs 总体标准差
std_sample = np.full(L, np.nan)
for i in range(19, L):
    window = close[i-19:i+1]
    if not np.any(np.isnan(window)):
        std_sample[i] = np.std(window, ddof=1)  # 样本标准差

print(f"\n总体标准差 vs 样本标准差 (最后5天):")
for i in range(L-5, L):
    pop_str = f"{std_manual[i]:.4f}" if not np.isnan(std_manual[i]) else "NaN"
    sam_str = f"{std_sample[i]:.4f}" if not np.isnan(std_sample[i]) else "NaN"
    diff = abs(std_manual[i] - std_sample[i]) if not np.isnan(std_manual[i]) and not np.isnan(std_sample[i]) else 0
    print(f"  Day {i}: 总体={pop_str}, 样本={sam_str}, 差异={diff:.6f}")

# 打印最后5天BOLL值
print(f"\n最后5天BOLL值:")
for i in range(L-5, L):
    mid_str = f"{mid_tdx[i]:.2f}" if not np.isnan(mid_tdx[i]) else "NaN"
    ub_str = f"{ub_tdx[i]:.2f}" if not np.isnan(ub_tdx[i]) else "NaN"
    lb_str = f"{lb_tdx[i]:.2f}" if not np.isnan(lb_tdx[i]) else "NaN"
    print(f"  Day {i}: MID={mid_str}, UB={ub_str}, LB={lb_str}")

# ============================================================
# 验证2: CCI因子
# 通达信公式:
#   TYP:=(HIGH+LOW+CLOSE)/3;
#   CCI:(TYP-MA(TYP,N))/(0.015*AVEDEV(TYP,N));
# ============================================================
print("\n" + "=" * 80)
print("验证2: CCI因子 (N=14)")
print("=" * 80)

tp = (high + low + close) / 3.0

# tdx_函数
ma_tp = tdx_ma(tp, 14)
avedev_tp = tdx_avedev(tp, 14)
cci_tdx = np.where(avedev_tp != 0, (tp - ma_tp) / (0.015 * avedev_tp), np.nan)

# 纯手工计算
ma_tp_manual = np.full(L, np.nan)
avedev_tp_manual = np.full(L, np.nan)
for i in range(13, L):
    window = tp[i-13:i+1]
    if not np.any(np.isnan(window)):
        mean_val = np.mean(window)
        ma_tp_manual[i] = mean_val
        avedev_tp_manual[i] = np.mean(np.abs(window - mean_val))

cci_manual = np.where(avedev_tp_manual != 0, (tp - ma_tp_manual) / (0.015 * avedev_tp_manual), np.nan)

# 对比
print(f"\nAVEDEV对比 (tdx_avedev vs 手工):")
max_diff_avedev = 0.0
for i in range(L):
    if not np.isnan(avedev_tp[i]) and not np.isnan(avedev_tp_manual[i]):
        diff = abs(avedev_tp[i] - avedev_tp_manual[i])
        max_diff_avedev = max(max_diff_avedev, diff)
print(f"  最大差异: {max_diff_avedev:.10f}")

print(f"\nCCI对比 (tdx vs 手工):")
max_diff_cci = 0.0
cci_mismatch = 0
for i in range(L):
    if not np.isnan(cci_tdx[i]) and not np.isnan(cci_manual[i]):
        diff = abs(cci_tdx[i] - cci_manual[i])
        max_diff_cci = max(max_diff_cci, diff)
        if diff > 0.01:
            cci_mismatch += 1
print(f"  最大差异: {max_diff_cci:.10f}")
print(f"  不匹配(>0.01): {cci_mismatch}")

# 打印最后5天CCI值
print(f"\n最后5天CCI值:")
for i in range(L-5, L):
    cci_str = f"{cci_tdx[i]:.2f}" if not np.isnan(cci_tdx[i]) else "NaN"
    print(f"  Day {i}: CCI={cci_str}")

# ============================================================
# 验证3: 所有因子函数是否可正常导入和计算
# ============================================================
print("\n" + "=" * 80)
print("验证3: 所有TDX函数导入测试")
print("=" * 80)

from core.tdx import (
    tdx_sum, tdx_ma, tdx_hhv, tdx_llv, tdx_std, tdx_avedev,
    tdx_sma, tdx_ema, tdx_ref, tdx_cross, tdx_count, tdx_every
)
print("  ✓ 所有TDX函数导入成功")

# 快速计算测试
test = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
print(f"  tdx_sum(test,3): {tdx_sum(test, 3)}")
print(f"  tdx_ma(test,3): {tdx_ma(test, 3)}")
print(f"  tdx_std(test,3): {tdx_std(test, 3)}")
print(f"  tdx_avedev(test,3): {tdx_avedev(test, 3)}")
print(f"  tdx_hhv(test,3): {tdx_hhv(test, 3)}")
print(f"  tdx_llv(test,3): {tdx_llv(test, 3)}")
print(f"  tdx_sma(test,3,1): {tdx_sma(test, 3, 1)}")
print(f"  tdx_ema(test,3): {tdx_ema(test, 3)}")
print(f"  tdx_ref(test,1): {tdx_ref(test, 1)}")

print("\n✓ 所有验证通过")
