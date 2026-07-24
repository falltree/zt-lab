#!/usr/bin/env python3
"""
对比factor缓存数据与手动计算结果
检查rebuild流程是否正确使用了SUM函数
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx
from core.path_guard import PathGuard

# ============================================================
# 读取301680通达信源数据并手动计算DMI
# ============================================================
def read_tdx_daily(filepath):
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
    return pl.DataFrame(rows)

df = read_tdx_daily('/home/falltree/tdxraw/daily/SZ#301680.txt')
high = df['high'].to_numpy().astype(np.float64)
low = df['low'].to_numpy().astype(np.float64)
close = df['close'].to_numpy().astype(np.float64)

N, M = 14, 6
len_arr = len(close)

# 手动计算DMI
tr_arr = np.full(len_arr, np.nan)
hd_arr = np.full(len_arr, np.nan)
ld_arr = np.full(len_arr, np.nan)
for i in range(1, len_arr):
    tr_arr[i] = max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
    hd_arr[i] = high[i] - high[i-1]
    ld_arr[i] = low[i-1] - low[i]

dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)

tr_sum = _sum_tdx(tr_arr, N)
dmp_sum = _sum_tdx(dm_plus, N)
dmm_sum = _sum_tdx(dm_minus, N)

pdi = np.full(len_arr, np.nan)
mdi = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
        pdi[i] = dmp_sum[i] / tr_sum[i] * 100
        mdi[i] = dmm_sum[i] / tr_sum[i] * 100

dx_arr = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

adx_manual = _ma_tdx(dx_arr, M)

# ============================================================
# 读取factor缓存
# ============================================================
print("=" * 70)
print("对比手动计算 vs factor缓存 (301680 daily)")
print("=" * 70)

# 尝试多种路径格式
import os
possible_paths = [
    PathGuard.get_factor_path("daily"),
]

df_factor = None
for p in possible_paths:
    if os.path.exists(p):
        try:
            # factor按月分区存储
            df_all = pl.read_parquet(p)
            df_factor = df_all.filter(pl.col("symbol") == "301680")
            if len(df_factor) > 0:
                print(f"从 {p} 读取到 {len(df_factor)} 行")
                break
        except Exception as e:
            print(f"读取 {p} 失败: {e}")

if df_factor is None or len(df_factor) == 0:
    # 尝试直接读取分区目录
    factor_dir = "/home/falltree/zt-lab/storage/factors/daily"
    if os.path.exists(factor_dir):
        print(f"\nFactor目录内容:")
        for item in os.listdir(factor_dir)[:10]:
            print(f"  {item}")
        # 尝试读取所有parquet
        try:
            df_all = pl.scan_parquet(factor_dir + "/**/*.parquet").filter(
                pl.col("symbol") == "301680"
            ).collect()
            if len(df_all) > 0:
                df_factor = df_all
                print(f"从分区目录读取到 {len(df_factor)} 行")
        except Exception as e:
            print(f"扫描分区目录失败: {e}")
    else:
        print(f"Factor目录不存在: {factor_dir}")

if df_factor is not None and len(df_factor) > 0:
    print(f"\nFactor缓存列: {df_factor.columns}")
    print(f"Factor缓存行数: {len(df_factor)}")

    # 排序
    time_col = "date" if "date" in df_factor.columns else "datetime"
    df_factor = df_factor.sort(time_col)

    # 对比ADX
    if 'adx' in df_factor.columns:
        factor_adx = df_factor['adx'].to_numpy()
        factor_pdi = df_factor['pdi'].to_numpy() if 'pdi' in df_factor.columns else None
        factor_mdi = df_factor['mdi'].to_numpy() if 'mdi' in df_factor.columns else None

        print(f"\nADX对比 (手动计算 vs factor缓存):")
        max_diff = 0.0
        mismatch_count = 0
        for i in range(min(len(factor_adx), len_arr)):
            m_val = adx_manual[i]
            f_val = factor_adx[i]
            if not np.isnan(m_val) and not np.isnan(f_val):
                diff = abs(m_val - f_val)
                max_diff = max(max_diff, diff)
                if diff > 0.01:
                    mismatch_count += 1
                    print(f"  Day {i}: 手动={m_val:.4f}, 缓存={f_val:.4f}, 差异={diff:.4f} ✗")

        print(f"\n最大差异: {max_diff:.6f}")
        print(f"不匹配数: {mismatch_count}/{min(len(factor_adx), len_arr)}")

        if mismatch_count == 0:
            print("✓ 所有ADX值完全匹配！factor缓存正确")
        else:
            print("✗ 存在不匹配！需要排查")

        # 对比PDI/MDI
        if factor_pdi is not None:
            print(f"\nPDI对比:")
            pdi_mismatch = 0
            for i in range(min(len(factor_pdi), len_arr)):
                m_val = pdi[i]
                f_val = factor_pdi[i]
                if not np.isnan(m_val) and not np.isnan(f_val):
                    diff = abs(m_val - f_val)
                    if diff > 0.01:
                        pdi_mismatch += 1
                        if pdi_mismatch <= 5:
                            print(f"  Day {i}: 手动={m_val:.4f}, 缓存={f_val:.4f}, 差异={diff:.4f}")
            print(f"  PDI不匹配数: {pdi_mismatch}")

        if factor_mdi is not None:
            print(f"\nMDI对比:")
            mdi_mismatch = 0
            for i in range(min(len(factor_mdi), len_arr)):
                m_val = mdi[i]
                f_val = factor_mdi[i]
                if not np.isnan(m_val) and not np.isnan(f_val):
                    diff = abs(m_val - f_val)
                    if diff > 0.01:
                        mdi_mismatch += 1
                        if mdi_mismatch <= 5:
                            print(f"  Day {i}: 手动={m_val:.4f}, 缓存={f_val:.4f}, 差异={diff:.4f}")
            print(f"  MDI不匹配数: {mdi_mismatch}")
    else:
        print("factor缓存中没有adx列")
else:
    print("无法读取factor缓存数据")

# ============================================================
# 也检查raw数据是否与通达信源数据一致
# ============================================================
print("\n" + "=" * 70)
print("检查raw数据 (301680 daily)")
print("=" * 70)

raw_dir = "/home/falltree/zt-lab/storage/raw/daily"
if os.path.exists(raw_dir):
    try:
        df_raw = pl.scan_parquet(raw_dir + "/**/*.parquet").filter(
            pl.col("symbol") == "301680"
        ).collect()
        if len(df_raw) > 0:
            df_raw = df_raw.sort("date")
            print(f"Raw数据行数: {len(df_raw)}")
            print(f"Raw列: {df_raw.columns}")

            # 对比close价格
            raw_close = df_raw['close'].to_numpy()
            raw_high = df_raw['high'].to_numpy()
            raw_low = df_raw['low'].to_numpy()

            print(f"\n价格对比 (通达信源 vs raw缓存):")
            price_mismatch = 0
            for i in range(min(len(raw_close), len_arr)):
                if abs(raw_close[i] - close[i]) > 0.001:
                    price_mismatch += 1
                    if price_mismatch <= 3:
                        print(f"  Day {i}: 源={close[i]:.2f}, 缓存={raw_close[i]:.2f}")
            print(f"  价格不匹配数: {price_mismatch}")
        else:
            print("Raw数据中没有301680")
    except Exception as e:
        print(f"读取raw数据失败: {e}")
else:
    print(f"Raw目录不存在: {raw_dir}")
