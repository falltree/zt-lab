#!/usr/bin/env python3
"""
用000637通达信原始文件手动计算ADX
对比factor缓存和通达信预期值39.41
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx

# ============================================================
# 读取000637通达信原始日线文件
# ============================================================
filepath = '/home/falltree/tdxraw/daily/SZ#000637.txt'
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
                'open': float(parts[1]),
                'high': float(parts[2]),
                'low': float(parts[3]),
                'close': float(parts[4]),
                'volume': int(parts[5]),
                'amount': float(parts[6]),
            })

df = pl.DataFrame(rows).sort('date')
print(f"000637 通达信源数据: {len(df)} 行")
print(f"日期范围: {df['date'][0]} ~ {df['date'][-1]}")

high = df['high'].to_numpy().astype(np.float64)
low = df['low'].to_numpy().astype(np.float64)
close = df['close'].to_numpy().astype(np.float64)

N, M = 14, 6
len_arr = len(close)

# ============================================================
# 手动计算DMI (完全按通达信公式)
# ============================================================
# TR, HD, LD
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

# DM+, DM-
dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)

# SUM
tr_sum = _sum_tdx(tr_arr, N)
dmp_sum = _sum_tdx(dm_plus, N)
dmm_sum = _sum_tdx(dm_minus, N)

# PDI, MDI
pdi = np.full(len_arr, np.nan)
mdi = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
        pdi[i] = dmp_sum[i] / tr_sum[i] * 100
        mdi[i] = dmm_sum[i] / tr_sum[i] * 100

# DX
dx_arr = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

# ADX = MA(DX, M)
adx = _ma_tdx(dx_arr, M)

# ============================================================
# 打印最后10天的结果
# ============================================================
print("\n" + "=" * 70)
print("000637 最后10天 ADX (通达信源数据手动计算)")
print("=" * 70)
for i in range(len_arr - 10, len_arr):
    adx_str = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
    pdi_str = f"{pdi[i]:.2f}" if not np.isnan(pdi[i]) else "NaN"
    mdi_str = f"{mdi[i]:.2f}" if not np.isnan(mdi[i]) else "NaN"
    dx_str = f"{dx_arr[i]:.2f}" if not np.isnan(dx_arr[i]) else "NaN"
    print(f"  {df['date'][i]}: PDI={pdi_str:>6s}, MDI={mdi_str:>6s}, DX={dx_str:>6s}, ADX={adx_str:>6s}")

# ============================================================
# 对比raw缓存数据
# ============================================================
print("\n" + "=" * 70)
print("对比通达信源数据 vs raw缓存 (000637)")
print("=" * 70)

df_raw = pl.scan_parquet('/home/falltree/zt-lab/storage/raw/daily/**/*.parquet').filter(
    pl.col("symbol") == "000637"
).collect().sort("date")

print(f"Raw缓存: {len(df_raw)} 行, 日期范围: {df_raw['date'][0]} ~ {df_raw['date'][-1]}")
print(f"通达信源: {len(df)} 行, 日期范围: {df['date'][0]} ~ {df['date'][-1]}")

# 对比最后20天的价格
raw_close = df_raw['close'].to_numpy()
raw_high = df_raw['high'].to_numpy()
raw_low = df_raw['low'].to_numpy()

print(f"\n最后20天价格对比 (通达信源 vs raw缓存):")
mismatch = 0
n_compare = min(20, len(df_raw), len(df))
for i in range(len(df_raw) - n_compare, len(df_raw)):
    raw_idx = i
    src_idx = len(df) - n_compare + (i - (len(df_raw) - n_compare))
    if src_idx < 0 or src_idx >= len(df):
        continue
    c_diff = abs(raw_close[raw_idx] - close[src_idx])
    h_diff = abs(raw_high[raw_idx] - high[src_idx])
    l_diff = abs(raw_low[raw_idx] - low[src_idx])
    match = "✓" if c_diff < 0.001 and h_diff < 0.001 and l_diff < 0.001 else "✗"
    if match == "✗":
        mismatch += 1
    date_raw = str(df_raw['date'][raw_idx])
    date_src = str(df['date'][src_idx])
    print(f"  raw[{date_raw}] vs src[{date_src}]: close={raw_close[raw_idx]:.2f}/{close[src_idx]:.2f}, "
          f"high={raw_high[raw_idx]:.2f}/{high[src_idx]:.2f}, low={raw_low[raw_idx]:.2f}/{low[src_idx]:.2f} {match}")

print(f"  不匹配数: {mismatch}")

# ============================================================
# 用raw缓存数据也计算一次ADX
# ============================================================
print("\n" + "=" * 70)
print("用raw缓存数据计算ADX (000637)")
print("=" * 70)

raw_h = raw_high.astype(np.float64)
raw_l = raw_low.astype(np.float64)
raw_c = raw_close.astype(np.float64)
raw_len = len(raw_c)

raw_tr = np.full(raw_len, np.nan)
raw_hd = np.full(raw_len, np.nan)
raw_ld = np.full(raw_len, np.nan)
for i in range(1, raw_len):
    raw_tr[i] = max(raw_h[i]-raw_l[i], abs(raw_h[i]-raw_c[i-1]), abs(raw_l[i]-raw_c[i-1]))
    raw_hd[i] = raw_h[i] - raw_h[i-1]
    raw_ld[i] = raw_l[i-1] - raw_l[i]

raw_dm_plus = np.where((raw_hd > 0) & (raw_hd > raw_ld), raw_hd, 0.0)
raw_dm_minus = np.where((raw_ld > 0) & (raw_ld > raw_hd), raw_ld, 0.0)

raw_tr_sum = _sum_tdx(raw_tr, N)
raw_dmp_sum = _sum_tdx(raw_dm_plus, N)
raw_dmm_sum = _sum_tdx(raw_dm_minus, N)

raw_pdi = np.full(raw_len, np.nan)
raw_mdi = np.full(raw_len, np.nan)
for i in range(raw_len):
    if not np.isnan(raw_tr_sum[i]) and raw_tr_sum[i] != 0.0:
        raw_pdi[i] = raw_dmp_sum[i] / raw_tr_sum[i] * 100
        raw_mdi[i] = raw_dmm_sum[i] / raw_tr_sum[i] * 100

raw_dx = np.full(raw_len, np.nan)
for i in range(raw_len):
    if not np.isnan(raw_pdi[i]) and not np.isnan(raw_mdi[i]):
        pd_md = raw_pdi[i] + raw_mdi[i]
        if pd_md != 0.0:
            raw_dx[i] = abs(raw_pdi[i] - raw_mdi[i]) / pd_md * 100

raw_adx = _ma_tdx(raw_dx, M)

print(f"最后10天 (raw缓存计算):")
for i in range(raw_len - 10, raw_len):
    adx_str = f"{raw_adx[i]:.2f}" if not np.isnan(raw_adx[i]) else "NaN"
    pdi_str = f"{raw_pdi[i]:.2f}" if not np.isnan(raw_pdi[i]) else "NaN"
    mdi_str = f"{raw_mdi[i]:.2f}" if not np.isnan(raw_mdi[i]) else "NaN"
    print(f"  {df_raw['date'][i]}: PDI={pdi_str:>6s}, MDI={mdi_str:>6s}, ADX={adx_str:>6s}")

# ============================================================
# 最终对比
# ============================================================
print("\n" + "=" * 70)
print("最终对比: 通达信源计算 vs raw缓存计算 vs factor缓存 vs 通达信预期39.41")
print("=" * 70)

df_factor = pl.scan_parquet('/home/falltree/zt-lab/storage/factors/daily/**/*.parquet').filter(
    pl.col("symbol") == "000637"
).collect().sort("date")
factor_adx = df_factor['adx'].to_numpy()

# 最后一天
last_src = adx[-1]
last_raw = raw_adx[-1]
last_factor = factor_adx[-1]
expected = 39.41

src_str = f"{last_src:.2f}" if not np.isnan(last_src) else "NaN"
raw_str = f"{last_raw:.2f}" if not np.isnan(last_raw) else "NaN"
factor_str = f"{last_factor:.2f}" if not np.isnan(last_factor) else "NaN"

print(f"  通达信源计算: {src_str}")
print(f"  Raw缓存计算:  {raw_str}")
print(f"  Factor缓存:   {factor_str}")
print(f"  通达信预期:    {expected}")
print(f"  日期: {df['date'][-1]} (源) / {df_raw['date'][-1]} (raw)")

# 检查数据行数差异
print(f"\n  通达信源数据行数: {len(df)}")
print(f"  Raw缓存数据行数:  {len(df_raw)}")
print(f"  差异: {len(df) - len(df_raw)} 行")

# 对比前5天和后5天的数据是否完全一致
print(f"\n  前5天数据对比:")
for i in range(min(5, len(df), len(df_raw))):
    src_date = str(df['date'][i])
    raw_date = str(df_raw['date'][i])
    src_close = close[i]
    raw_c_val = raw_close[i]
    match = "✓" if abs(src_close - raw_c_val) < 0.001 else "✗"
    print(f"    源[{src_date}]={src_close:.2f} vs 缓存[{raw_date}]={raw_c_val:.2f} {match}")
