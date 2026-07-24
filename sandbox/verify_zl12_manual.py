#!/usr/bin/env python3
"""
纯手工验证ZL12 - 用通达信原始公式，不依赖任何tdx模块
对比factor缓存，确认ZL12是否正确
"""
import numpy as np
import polars as pl

# ============================================================
# 读取000711 min60 raw数据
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

# ============================================================
# 通达信ZLCC原始公式:
# QJ0:=AMO/(IF(HIGH=LOW,4,HIGH-LOW));
# JJ:=(HIGH+LOW+CLOSE)/3;
# QJ1:=IF(HIGH=LOW,1,MIN(O,C)-L)*QJ0;
# QJ2:=IF(HIGH=LOW,1,JJ-MIN(O,C))*QJ0;
# QJ3:=IF(HIGH=LOW,1,MAX(O,C)-JJ)*QJ0;
# QJ4:=IF(HIGH=LOW,1,H-MAX(O,C))*QJ0;
# DT:=((QJ1+QJ2)-(QJ3+QJ4));
# ZL12:SUM(DT,250);
# 
# 注意：通达信AMO单位是元，raw中amount单位是万元
# ============================================================

# 方式1: 用万元直接算
dt_wan = np.zeros(L)
for i in range(L):
    h, l, c, o, a = high[i], low[i], close[i], open_a[i], amount[i]
    if h == l:
        qj0 = a / 4.0
        qj1 = qj0 * 1
        qj2 = qj0 * 1
        qj3 = qj0 * 1
        qj4 = qj0 * 1
    else:
        qj0 = a / (h - l)
        min_oc = min(o, c)
        max_oc = max(o, c)
        jj = (h + l + c) / 3.0
        qj1 = (min_oc - l) * qj0
        qj2 = (jj - min_oc) * qj0
        qj3 = (max_oc - jj) * qj0
        qj4 = (h - max_oc) * qj0
    dt_wan[i] = (qj1 + qj2) - (qj3 + qj4)

# 方式2: 用元算 (amount * 10000)
dt_yuan = np.zeros(L)
for i in range(L):
    h, l, c, o, a = high[i], low[i], close[i], open_a[i], amount[i] * 10000
    if h == l:
        qj0 = a / 4.0
        qj1 = qj0 * 1
        qj2 = qj0 * 1
        qj3 = qj0 * 1
        qj4 = qj0 * 1
    else:
        qj0 = a / (h - l)
        min_oc = min(o, c)
        max_oc = max(o, c)
        jj = (h + l + c) / 3.0
        qj1 = (min_oc - l) * qj0
        qj2 = (jj - min_oc) * qj0
        qj3 = (max_oc - jj) * qj0
        qj4 = (h - max_oc) * qj0
    dt_yuan[i] = (qj1 + qj2) - (qj3 + qj4)

# SUM递推 (通达信语义)
def tdx_sum_manual(arr, n):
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

zl12_wan = tdx_sum_manual(dt_wan, 250)
zl12_yuan = tdx_sum_manual(dt_yuan, 250)

# ============================================================
# 读取factor缓存
# ============================================================
df_factor = pl.scan_parquet('/home/falltree/zt-lab/storage/factors/min60/**/*.parquet').filter(
    pl.col("symbol") == "000711"
).collect().sort("datetime")
f_zl12 = df_factor['zl12'].to_numpy()

# ============================================================
# 对比
# ============================================================
print("\n" + "=" * 100)
print("ZL12对比: 手工公式 vs factor缓存")
print("=" * 100)
print(f"{'datetime':>22s} | {'万元单位':>14s} {'元单位':>16s} {'元/10000':>14s} {'缓存':>14s} | 万-缓存 元/10000-缓存")
print("-" * 120)

for i in range(L - 10, L):
    z_w = f"{zl12_wan[i]:.2f}"
    z_y = f"{zl12_yuan[i]:.2f}"
    z_y10k = f"{zl12_yuan[i]/10000:.4f}"
    z_f = f"{f_zl12[i]:.2f}" if not np.isnan(f_zl12[i]) else "NaN"
    
    d_w = abs(zl12_wan[i] - f_zl12[i]) if not np.isnan(f_zl12[i]) else float('inf')
    d_y = abs(zl12_yuan[i] / 10000.0 - f_zl12[i]) if not np.isnan(f_zl12[i]) else float('inf')
    
    print(f"{str(df_raw['datetime'][i]):>22s} | {z_w:>14s} {z_y:>16s} {z_y10k:>14s} {z_f:>14s} | {d_w:.2f} {d_y:.4f}")

# ============================================================
# 整体统计
# ============================================================
print("\n" + "=" * 100)
print("整体差异统计")
print("=" * 100)

# 万元 vs 缓存
wan_max = 0.0
wan_mm = 0
for i in range(L):
    if not np.isnan(f_zl12[i]):
        d = abs(zl12_wan[i] - f_zl12[i])
        wan_max = max(wan_max, d)
        if d > 100:
            wan_mm += 1

# 元/10000 vs 缓存
yuan_max = 0.0
yuan_mm = 0
for i in range(L):
    if not np.isnan(f_zl12[i]):
        d = abs(zl12_yuan[i] / 10000.0 - f_zl12[i])
        yuan_max = max(yuan_max, d)
        if d > 100:
            yuan_mm += 1

# 万元 vs 元/10000 (理论上应该相等)
cross_max = 0.0
for i in range(L):
    d = abs(zl12_wan[i] - zl12_yuan[i] / 10000.0)
    cross_max = max(cross_max, d)

print(f"  万元 vs 缓存: 最大差异={wan_max:.4f}, 不匹配(>100)={wan_mm}")
print(f"  元/10000 vs 缓存: 最大差异={yuan_max:.4f}, 不匹配(>100)={yuan_mm}")
print(f"  万元 vs 元/10000: 最大差异={cross_max:.10f} (理论上应=0)")

# ============================================================
# 检查通达信原始数据中的amount单位
# ============================================================
print("\n" + "=" * 100)
print("检查通达信源数据amount单位")
print("=" * 100)

# 读取通达信原始5分钟数据
filepath = '/home/falltree/tdxraw/daily/SZ#000711.txt'
import os
if os.path.exists(filepath):
    with open(filepath, 'r', encoding='gbk') as f:
        lines = f.readlines()
    # 读取最后5天的amount
    print(f"通达信源文件最后5天:")
    for line in lines[-5:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) >= 7:
            date = parts[0]
            vol = int(parts[5])  # 成交量（股）
            amo = float(parts[6])  # 成交额（元）
            print(f"  {date}: 成交量={vol}股={vol/100:.0f}手, 成交额={amo:.0f}元={amo/10000:.2f}万元")
    
    # 对比raw缓存中的amount
    print(f"\nraw缓存中000711 daily最后5天:")
    df_daily = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/daily/**/*.parquet').filter(
        pl.col("symbol") == "000711"
    ).collect().sort("date")
    if len(df_daily) > 0:
        for i in range(len(df_daily)-5, len(df_daily)):
            d = df_daily['date'][i]
            v = df_daily['volume'][i]
            a = df_daily['amount'][i]
            print(f"  {d}: volume={v}手, amount={a:.2f}万元")
else:
    print(f"通达信源文件不存在: {filepath}")

# ============================================================
# 关键验证：amount单位对ZL12的影响
# ============================================================
print("\n" + "=" * 100)
print("关键验证：amount单位对ZL12的影响")
print("=" * 100)

# 如果通达信AMO是元，raw中amount是万元
# 那么qj0 = AMO/(H-L) 在通达信中是 元/(元)
# 而我们用万元算: qj0 = 万元/(元) = 万元/元
# 这导致DT的量级差10000倍

# 但ZL12是SUM(DT,250)，如果DT差10000倍，ZL12也差10000倍
# 所以如果缓存值是万元单位，那和万元计算应该匹配
# 如果缓存值是元单位，那和元计算应该匹配

# 检查：缓存值的量级
print(f"  缓存ZL12最后值: {f_zl12[-1]:.2f}")
print(f"  万元计算最后值: {zl12_wan[-1]:.2f}")
print(f"  元计算最后值: {zl12_yuan[-1]:.2f}")
print(f"  元/10000最后值: {zl12_yuan[-1]/10000:.2f}")

# 判断哪个更接近
d_wan = abs(zl12_wan[-1] - f_zl12[-1])
d_yuan10k = abs(zl12_yuan[-1] / 10000 - f_zl12[-1])
if d_wan < d_yuan10k:
    print(f"\n  → 缓存使用万元单位计算 (差异={d_wan:.2f} vs {d_yuan10k:.2f})")
else:
    print(f"\n  → 缓存使用元/10000单位计算 (差异={d_yuan10k:.2f} vs {d_wan:.2f})")

# ============================================================
# 检查ZLCC因子代码中的amount使用
# ============================================================
print("\n" + "=" * 100)
print("ZLCC因子代码中的amount使用")
print("=" * 100)

# 读取ZLCC代码
zlcc_path = '/home/falltree/zt-lab/engines/factors/validated/zlcc/zlcc.py'
with open(zlcc_path, 'r') as f:
    for i, line in enumerate(f, 1):
        if 'amount' in line.lower():
            print(f"  Line {i}: {line.rstrip()}")
