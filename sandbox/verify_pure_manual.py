#!/usr/bin/env python3
"""
完全独立手动计算 000711 min60 的 RSI3、ZL12、ADX
不导入任何 tdx 模块，纯 numpy 实现
用通达信原始公式逐行计算
"""
import numpy as np
import polars as pl

# ============================================================
# 读取 000711 min60 raw 数据
# ============================================================
df_raw = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")

high = df_raw['high'].to_numpy().astype(np.float64)
low = df_raw['low'].to_numpy().astype(np.float64)
close = df_raw['close'].to_numpy().astype(np.float64)
open_a = df_raw['open'].to_numpy().astype(np.float64)
amount = df_raw['amount'].to_numpy().astype(np.float64)  # 万元
L = len(close)

print(f"000711 min60 raw: {L} 行")
print(f"日期范围: {df_raw['datetime'][0]} ~ {df_raw['datetime'][-1]}")

# ============================================================
# 纯手工实现通达信函数（不依赖任何 tdx 模块）
# ============================================================

def my_ref(arr, n):
    """REF(X,N) - 引用N周期前的值"""
    out = np.full(len(arr), np.nan)
    for i in range(n, len(arr)):
        out[i] = arr[i - n]
    return out

def my_sma(arr, n, m=1):
    """
    通达信 SMA(X,N,M)
    Y[0] = X[0] (第一个有效值=自身)
    Y[i] = (M*X[i] + (N-M)*Y[i-1]) / N
    NaN时继承前值
    """
    out = np.full(len(arr), np.nan)
    # 找第一个有效值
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
            out[i] = out[i - 1]  # NaN继承前值
        else:
            if np.isnan(out[i - 1]):
                out[i] = arr[i]  # 前值NaN则重新开始
            else:
                out[i] = (m * arr[i] + (n - m) * out[i - 1]) / n
    return out

def my_sum(arr, n):
    """
    通达信 SUM(X,N) - 递推式
    不足N天: 累计
    达到N天后: 滚动窗口
    NaN当作0
    """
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

def my_ma(arr, n):
    """
    通达信 MA(X,N) - 简单移动平均
    窗口内必须全部有效才计算
    """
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
# 计算 RSI3: RSI(CLOSE, 24)
# 通达信公式:
#   LC := REF(CLOSE,1);
#   RSI: SMA(MAX(CLOSE-LC,0),N,1) / SMA(ABS(CLOSE-LC),N,1) * 100
# ============================================================
print("\n" + "=" * 80)
print("RSI3 计算 (N=24)")
print("=" * 80)

lc = my_ref(close, 1)
diff = close - lc  # 涨跌
up = np.where(diff > 0, diff, 0.0)    # 上涨部分
dn = np.abs(diff)                       # 绝对涨跌

# 注意：通达信RSI公式是 SMA(up,N,1) / SMA(abs,N,1) * 100
# 不是 SMA(up,N,1) / (SMA(up,N,1)+SMA(down,N,1)) * 100
avg_up = my_sma(up, 24, 1)
avg_abs = my_sma(dn, 24, 1)

rsi3 = np.full(L, np.nan)
for i in range(L):
    if not np.isnan(avg_abs[i]) and avg_abs[i] != 0.0:
        rsi3[i] = avg_up[i] / avg_abs[i] * 100.0

# 也用另一种公式算（当前代码的方式）
down_only = np.where(diff < 0, -diff, 0.0)  # 下跌部分
avg_up2 = my_sma(up, 24, 1)
avg_dn2 = my_sma(down_only, 24, 1)
rsi3_v2 = np.full(L, np.nan)
for i in range(L):
    if not np.isnan(avg_up2[i]) and not np.isnan(avg_dn2[i]):
        denom = avg_up2[i] + avg_dn2[i]
        if denom != 0.0:
            rsi3_v2[i] = avg_up2[i] / denom * 100.0

# ============================================================
# 计算 ADX (N=14, M=6)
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
print("\n" + "=" * 80)
print("ADX 计算 (N=14, M=6)")
print("=" * 80)

ref_c = my_ref(close, 1)
ref_h = my_ref(high, 1)
ref_l = my_ref(low, 1)

tr = np.full(L, np.nan)
hd = np.full(L, np.nan)
ld = np.full(L, np.nan)
for i in range(1, L):
    tr[i] = max(high[i] - low[i], abs(high[i] - ref_c[i]), abs(low[i] - ref_c[i]))
    hd[i] = high[i] - ref_h[i]
    ld[i] = ref_l[i] - low[i]

dmp_raw = np.where((hd > 0) & (hd > ld), hd, 0.0)
dmm_raw = np.where((ld > 0) & (ld > hd), ld, 0.0)

mtr = my_sum(tr, 14)
dmp = my_sum(dmp_raw, 14)
dmm = my_sum(dmm_raw, 14)

pdi = np.full(L, np.nan)
mdi = np.full(L, np.nan)
for i in range(L):
    if mtr[i] != 0.0:
        pdi[i] = dmp[i] * 100.0 / mtr[i]
        mdi[i] = dmm[i] * 100.0 / mtr[i]

dx = np.full(L, np.nan)
for i in range(L):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        s = pdi[i] + mdi[i]
        if s != 0.0:
            dx[i] = abs(pdi[i] - mdi[i]) / s * 100.0

adx = my_ma(dx, 6)

# ============================================================
# 计算 ZL12 (SUM(dt, 250))
# 通达信ZLCC公式:
#   QJ0:=AMO/(H-L);  (当H=L时QJ0:=AMO/4)
#   JJ:=(H+L+C)/3;
#   QJ1:=QJ0*(MIN(O,C)-L);
#   QJ2:=QJ0*(JJ-MIN(O,C));
#   QJ3:=QJ0*(MAX(O,C)-JJ);
#   QJ4:=QJ0*(H-MAX(O,C));
#   DT:=QJ1+QJ2-(QJ3+QJ4);
#   ZL12:SUM(DT,250);
# 注意：AMO单位是元，但raw中amount是万元，需*10000
# ============================================================
print("\n" + "=" * 80)
print("ZL12 计算 (N=250)")
print("=" * 80)

# 用万元直接算
dt_arr = np.zeros(L)
for i in range(L):
    h, l, c, o, a = high[i], low[i], close[i], open_a[i], amount[i]
    if h == l:
        qj0 = a / 4.0
    else:
        qj0 = a / (h - l)
    jj = (h + l + c) / 3.0
    min_oc = min(o, c)
    max_oc = max(o, c)
    qj1 = qj0 * (min_oc - l)
    qj2 = qj0 * (jj - min_oc)
    qj3 = qj0 * (max_oc - jj)
    qj4 = qj0 * (h - max_oc)
    dt_arr[i] = (qj1 + qj2) - (qj3 + qj4)

zl12_wan = my_sum(dt_arr, 250)

# 用元算（amount * 10000）
dt_arr2 = np.zeros(L)
for i in range(L):
    h, l, c, o, a = high[i], low[i], close[i], open_a[i], amount[i] * 10000
    if h == l:
        qj0 = a / 4.0
    else:
        qj0 = a / (h - l)
    jj = (h + l + c) / 3.0
    min_oc = min(o, c)
    max_oc = max(o, c)
    qj1 = qj0 * (min_oc - l)
    qj2 = qj0 * (jj - min_oc)
    qj3 = qj0 * (max_oc - jj)
    qj4 = qj0 * (h - max_oc)
    dt_arr2[i] = (qj1 + qj2) - (qj3 + qj4)

zl12_yuan = my_sum(dt_arr2, 250)

# ============================================================
# 读取 factor 缓存
# ============================================================
df_factor = pl.scan_parquet('/home/falltree/zt-lab/storage/factors/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")

f_rsi3 = df_factor['rsi3'].to_numpy()
f_adx = df_factor['adx'].to_numpy()
f_zl12 = df_factor['zl12'].to_numpy()

# ============================================================
# 对比最后10个时间点
# ============================================================
print("\n" + "=" * 100)
print("最后10个时间点对比: 手工公式 vs factor缓存")
print("=" * 100)
print(f"{'datetime':>22s} | {'RSI3手工':>8s} {'RSI3缓存':>8s} {'R差':>6s} | {'ADX手工':>8s} {'ADX缓存':>8s} {'A差':>6s} | {'ZL12手工(万)':>12s} {'ZL12手工(元)':>12s} {'ZL12缓存':>10s}")
print("-" * 130)

for i in range(L - 10, L):
    r_h = f"{rsi3[i]:.2f}" if not np.isnan(rsi3[i]) else "NaN"
    r_f = f"{f_rsi3[i]:.2f}" if not np.isnan(f_rsi3[i]) else "NaN"
    r_d = f"{abs(rsi3[i]-f_rsi3[i]):.2f}" if not np.isnan(rsi3[i]) and not np.isnan(f_rsi3[i]) else "inf"
    
    a_h = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
    a_f = f"{f_adx[i]:.2f}" if not np.isnan(f_adx[i]) else "NaN"
    a_d = f"{abs(adx[i]-f_adx[i]):.2f}" if not np.isnan(adx[i]) and not np.isnan(f_adx[i]) else "inf"
    
    z_w = f"{zl12_wan[i]:.2f}"
    z_y = f"{zl12_yuan[i]:.2f}"
    z_f = f"{f_zl12[i]:.2f}" if not np.isnan(f_zl12[i]) else "NaN"
    
    print(f"{str(df_raw['datetime'][i]):>22s} | {r_h:>8s} {r_f:>8s} {r_d:>6s} | {a_h:>8s} {a_f:>8s} {a_d:>6s} | {z_w:>12s} {z_y:>12s} {z_f:>10s}")

# ============================================================
# 也对比 RSI3 两种公式
# ============================================================
print("\n" + "=" * 100)
print("RSI3 两种公式对比 (最后10个)")
print("=" * 100)
print(f"{'datetime':>22s} | {'V1:up/abs':>10s} {'V2:up/(up+dn)':>14s} {'缓存':>8s} | V1-缓存 V2-缓存")
print("-" * 100)

for i in range(L - 10, L):
    v1 = f"{rsi3[i]:.2f}" if not np.isnan(rsi3[i]) else "NaN"
    v2 = f"{rsi3_v2[i]:.2f}" if not np.isnan(rsi3_v2[i]) else "NaN"
    fc = f"{f_rsi3[i]:.2f}" if not np.isnan(f_rsi3[i]) else "NaN"
    
    d1 = f"{abs(rsi3[i]-f_rsi3[i]):.2f}" if not np.isnan(rsi3[i]) and not np.isnan(f_rsi3[i]) else "inf"
    d2 = f"{abs(rsi3_v2[i]-f_rsi3[i]):.2f}" if not np.isnan(rsi3_v2[i]) and not np.isnan(f_rsi3[i]) else "inf"
    
    print(f"{str(df_raw['datetime'][i]):>22s} | {v1:>10s} {v2:>14s} {fc:>8s} | {d1:>6s} {d2:>6s}")

# ============================================================
# ZL12 两种单位对比
# ============================================================
print("\n" + "=" * 100)
print("ZL12 单位对比 (最后10个)")
print("=" * 100)
print(f"{'datetime':>22s} | {'万元单位':>12s} {'元单位':>14s} {'缓存':>12s} | 万-缓存 元/10000-缓存")
print("-" * 120)

for i in range(L - 10, L):
    z_w = f"{zl12_wan[i]:.2f}"
    z_y = f"{zl12_yuan[i]:.2f}"
    z_f = f"{f_zl12[i]:.2f}" if not np.isnan(f_zl12[i]) else "NaN"
    
    d_w = abs(zl12_wan[i] - f_zl12[i]) if not np.isnan(f_zl12[i]) else float('inf')
    d_y = abs(zl12_yuan[i] / 10000.0 - f_zl12[i]) if not np.isnan(f_zl12[i]) else float('inf')
    
    print(f"{str(df_raw['datetime'][i]):>22s} | {z_w:>12s} {z_y:>14s} {z_f:>12s} | {d_w:.2f} {d_y:.2f}")

# ============================================================
# 整体统计
# ============================================================
print("\n" + "=" * 100)
print("整体差异统计")
print("=" * 100)

# RSI3 V1
rsi3_v1_max = 0.0
rsi3_v1_mm = 0
for i in range(L):
    if not np.isnan(rsi3[i]) and not np.isnan(f_rsi3[i]):
        d = abs(rsi3[i] - f_rsi3[i])
        rsi3_v1_max = max(rsi3_v1_max, d)
        if d > 0.5:
            rsi3_v1_mm += 1

# RSI3 V2
rsi3_v2_max = 0.0
rsi3_v2_mm = 0
for i in range(L):
    if not np.isnan(rsi3_v2[i]) and not np.isnan(f_rsi3[i]):
        d = abs(rsi3_v2[i] - f_rsi3[i])
        rsi3_v2_max = max(rsi3_v2_max, d)
        if d > 0.5:
            rsi3_v2_mm += 1

# ADX
adx_max = 0.0
adx_mm = 0
for i in range(L):
    if not np.isnan(adx[i]) and not np.isnan(f_adx[i]):
        d = abs(adx[i] - f_adx[i])
        adx_max = max(adx_max, d)
        if d > 0.5:
            adx_mm += 1

# ZL12 万元
zl12_wan_max = 0.0
zl12_wan_mm = 0
for i in range(L):
    if not np.isnan(f_zl12[i]):
        d = abs(zl12_wan[i] - f_zl12[i])
        zl12_wan_max = max(zl12_wan_max, d)
        if d > 100:
            zl12_wan_mm += 1

# ZL12 元/10000
zl12_yuan_max = 0.0
zl12_yuan_mm = 0
for i in range(L):
    if not np.isnan(f_zl12[i]):
        d = abs(zl12_yuan[i] / 10000.0 - f_zl12[i])
        zl12_yuan_max = max(zl12_yuan_max, d)
        if d > 100:
            zl12_yuan_mm += 1

print(f"  RSI3 V1(up/abs):   最大差异={rsi3_v1_max:.4f}, 不匹配(>0.5)={rsi3_v1_mm}")
print(f"  RSI3 V2(up/(up+dn)): 最大差异={rsi3_v2_max:.4f}, 不匹配(>0.5)={rsi3_v2_mm}")
print(f"  ADX:               最大差异={adx_max:.4f}, 不匹配(>0.5)={adx_mm}")
print(f"  ZL12(万元):        最大差异={zl12_wan_max:.4f}, 不匹配(>100)={zl12_wan_mm}")
print(f"  ZL12(元/10000):    最大差异={zl12_yuan_max:.4f}, 不匹配(>100)={zl12_yuan_mm}")
