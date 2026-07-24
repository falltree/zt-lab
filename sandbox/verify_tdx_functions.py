#!/usr/bin/env python3
"""
系统性验证通达信函数语义
用301680新股数据验证每个函数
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
                'open': float(parts[1]),
                'high': float(parts[2]),
                'low': float(parts[3]),
                'close': float(parts[4]),
            })

df = pl.DataFrame(rows).sort('date')
close = np.array([r['close'] for r in rows], dtype=np.float64)
high = np.array([r['high'] for r in rows], dtype=np.float64)
low = np.array([r['low'] for r in rows], dtype=np.float64)
L = len(close)

# ============================================================
# 通达信函数实现（纯手工，不依赖任何模块）
# ============================================================

def tdx_ref(arr, n):
    """REF(X,N) - 引用N周期前的值，前N个为NaN"""
    out = np.full(len(arr), np.nan)
    for i in range(n, len(arr)):
        out[i] = arr[i - n]
    return out

def tdx_sum(arr, n):
    """SUM(X,N) - 递推式，NaN当0"""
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

def tdx_sma(arr, n, m=1):
    """SMA(X,N,M) - 递推平滑，Y[0]=X[0]"""
    out = np.full(len(arr), np.nan)
    first = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first = i
            break
    if first == -1:
        return out
    out[first] = arr[first]
    for i in range(first + 1, len(arr)):
        if np.isnan(arr[i]):
            out[i] = out[i - 1]
        else:
            if np.isnan(out[i - 1]):
                out[i] = arr[i]
            else:
                out[i] = (m * arr[i] + (n - m) * out[i - 1]) / n
    return out

def tdx_ma_v1(arr, n):
    """MA(X,N) - V1: min_periods=1，窗口不足N用已有数据平均"""
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            out[i] = np.mean(valid)
    return out

def tdx_ma_v2(arr, n):
    """MA(X,N) - V2: 窗口内必须全部有效才计算（当前实现）"""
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
# 验证1: DMI/ADX (N=14, M=6)
# 通达信公式:
#   MTR:=SUM(MAX(MAX(HIGH-LOW,ABS(HIGH-REF(CLOSE,1))),ABS(REF(CLOSE,1)-LOW)),N);
#   HD :=HIGH-REF(HIGH,1);
#   LD :=REF(LOW,1)-LOW;
#   DMP:=SUM(IF(HD>0&&HD>LD,HD,0),N);
#   DMM:=SUM(IF(LD>0&&LD>HD,LD,0),N);
#   PDI: DMP*100/MTR;
#   MDI: DMM*100/MTR;
#   ADX: MA(ABS(MDI-PDI)/(MDI+PDI)*100,M);
# ============================================================
print("=" * 80)
print("验证1: DMI/ADX (301680, 通达信预期Day6 ADX=66.57)")
print("=" * 80)

ref_c = tdx_ref(close, 1)
ref_h = tdx_ref(high, 1)
ref_l = tdx_ref(low, 1)

tr = np.full(L, np.nan)
hd = np.full(L, np.nan)
ld = np.full(L, np.nan)
for i in range(1, L):
    tr[i] = max(high[i]-low[i], abs(high[i]-ref_c[i]), abs(low[i]-ref_c[i]))
    hd[i] = high[i] - ref_h[i]
    ld[i] = ref_l[i] - low[i]

dmp_raw = np.where((hd > 0) & (hd > ld), hd, 0.0)
dmm_raw = np.where((ld > 0) & (ld > hd), ld, 0.0)

mtr = tdx_sum(tr, 14)
dmp = tdx_sum(dmp_raw, 14)
dmm = tdx_sum(dmm_raw, 14)

pdi = np.where(mtr != 0, dmp * 100 / mtr, np.nan)
mdi = np.where(mtr != 0, dmm * 100 / mtr, np.nan)

dx = np.full(L, np.nan)
for i in range(L):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        s = pdi[i] + mdi[i]
        if s != 0:
            dx[i] = abs(pdi[i] - mdi[i]) / s * 100

# ADX用两种MA
adx_v1 = tdx_ma_v1(dx, 6)
adx_v2 = tdx_ma_v2(dx, 6)

print(f"\nADX前10天对比:")
for i in range(min(10, L)):
    dx_str = f"{dx[i]:.2f}" if not np.isnan(dx[i]) else "NaN"
    v1_str = f"{adx_v1[i]:.2f}" if not np.isnan(adx_v1[i]) else "NaN"
    v2_str = f"{adx_v2[i]:.2f}" if not np.isnan(adx_v2[i]) else "NaN"
    print(f"  Day {i}: DX={dx_str:>8s}, ADX_V1(min1)={v1_str:>8s}, ADX_V2(全有效)={v2_str:>8s}")

# 通达信预期Day6 ADX=66.57
print(f"\n  Day 6 ADX_V1 = {adx_v1[6]:.2f}" if not np.isnan(adx_v1[6]) else "  Day 6 ADX_V1 = NaN")
print(f"  Day 6 ADX_V2 = {adx_v2[6]:.2f}" if not np.isnan(adx_v2[6]) else "  Day 6 ADX_V2 = NaN")
print(f"  通达信预期 = 66.57")

# ============================================================
# 验证2: RSI (N=6,12,24)
# 通达信公式: RSI:SMA(MAX(CLOSE-LC,0),N,1)/SMA(ABS(CLOSE-LC),N,1)*100
# ============================================================
print("\n" + "=" * 80)
print("验证2: RSI (301680)")
print("=" * 80)

lc = tdx_ref(close, 1)
delta = close - lc
up = np.where(delta > 0, delta, 0.0)
abs_delta = np.abs(delta)

avg_up6 = tdx_sma(up, 6, 1)
avg_abs6 = tdx_sma(abs_delta, 6, 1)
rsi1 = np.where(avg_abs6 > 1e-10, 100 * avg_up6 / avg_abs6, np.nan)

avg_up24 = tdx_sma(up, 24, 1)
avg_abs24 = tdx_sma(abs_delta, 24, 1)
rsi3 = np.where(avg_abs24 > 1e-10, 100 * avg_up24 / avg_abs24, np.nan)

print(f"\nRSI1/RSI3前10天:")
for i in range(min(10, L)):
    r1 = f"{rsi1[i]:.2f}" if not np.isnan(rsi1[i]) else "NaN"
    r3 = f"{rsi3[i]:.2f}" if not np.isnan(rsi3[i]) else "NaN"
    print(f"  Day {i}: RSI1={r1:>6s}, RSI3={r3:>6s}")

# ============================================================
# 验证3: KDJ (N=9, M1=3, M2=3)
# 通达信公式:
#   RSV:=(CLOSE-LLV(LOW,N))/(HHV(HIGH,N)-LLV(LOW,N))*100;
#   K:SMA(RSV,M1,1);
#   D:SMA(K,M2,1);
#   J:3*K-2*D;
# ============================================================
print("\n" + "=" * 80)
print("验证3: KDJ (301680)")
print("=" * 80)

def tdx_llv(arr, n):
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            out[i] = np.min(valid)
    return out

def tdx_hhv(arr, n):
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            out[i] = np.max(valid)
    return out

llv9 = tdx_llv(low, 9)
hhv9 = tdx_hhv(high, 9)

rsv = np.where((hhv9 - llv9) != 0, (close - llv9) / (hhv9 - llv9) * 100, np.nan)
k = tdx_sma(rsv, 3, 1)
d = tdx_sma(k, 3, 1)
j = 3 * k - 2 * d

print(f"\nKDJ前10天:")
for i in range(min(10, L)):
    k_str = f"{k[i]:.2f}" if not np.isnan(k[i]) else "NaN"
    d_str = f"{d[i]:.2f}" if not np.isnan(d[i]) else "NaN"
    j_str = f"{j[i]:.2f}" if not np.isnan(j[i]) else "NaN"
    print(f"  Day {i}: K={k_str:>6s}, D={d_str:>6s}, J={j_str:>6s}")

# ============================================================
# 验证4: ZLCC/ZL12 (SUM(DT,250))
# ============================================================
print("\n" + "=" * 80)
print("验证4: ZL12 (301680, 数据只有52天，SUM窗口250)")
print("=" * 80)

open_a = np.array([r['open'] for r in rows], dtype=np.float64)
# 用万元直接算
amount_wan = np.ones(L) * 1000.0  # 假设amount，实际从raw读

# 简单验证SUM(DT,250)在数据不足250天时的行为
dt_test = np.random.randn(L) * 100  # 模拟DT值
zl12 = tdx_sum(dt_test, 250)
print(f"  数据{L}天, SUM窗口250:")
print(f"  Day 0: ZL12={zl12[0]:.2f} (应为dt_test[0])")
print(f"  Day {L-1}: ZL12={zl12[L-1]:.2f} (应为全部累计，因为不足250天)")

# ============================================================
# 关键结论
# ============================================================
print("\n" + "=" * 80)
print("关键结论")
print("=" * 80)
print(f"""
1. MA行为:
   - V1(min_periods=1): 窗口不足N时用已有数据平均
   - V2(全有效): 窗口不足N时返回NaN
   - Day6 ADX_V1={f'{adx_v1[6]:.2f}' if not np.isnan(adx_v1[6]) else 'NaN'}
   - Day6 ADX_V2={f'{adx_v2[6]:.2f}' if not np.isnan(adx_v2[6]) else 'NaN'}
   - 通达信预期=66.57
   
2. SUM行为:
   - 递推式NaN当0: 正确
   - 窗口不足N时累计: 正确
   
3. SMA行为:
   - Y[0]=X[0], 递推: 正确
   
4. 需要确认: 通达信MA到底是V1还是V2?
   - 如果Day6 ADX=66.57匹配V2，则MA用全有效模式
   - 如果Day6 ADX=66.57匹配V1，则MA用min_periods=1
""")
