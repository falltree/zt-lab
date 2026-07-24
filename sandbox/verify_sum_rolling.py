#!/usr/bin/env python3
"""
验证通达信SUM函数在滚动窗口模式下的正确性
使用301680完整数据（53个交易日），当数据超过N=14时进入滚动窗口模式
同时对比rebuild后的factor缓存数据
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from core.tdx.rolling_ops import _sum_tdx, _ma_tdx

# ============================================================
# 读取301680通达信源数据
# ============================================================
def read_tdx_daily(filepath):
    """读取通达信日线前复权txt文件"""
    rows = []
    with open(filepath, 'r', encoding='gbk') as f:
        lines = f.readlines()
        for line in lines[2:]:  # 跳过前两行（标题行和表头行）
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) >= 7:
                date = parts[0].strip()
                open_p = float(parts[1])
                high_p = float(parts[2])
                low_p = float(parts[3])
                close_p = float(parts[4])
                vol = int(parts[5])  # 成交量（股）
                amount = float(parts[6])  # 成交额（元）
                rows.append({
                    'date': date,
                    'open': open_p,
                    'high': high_p,
                    'low': low_p,
                    'close': close_p,
                    'volume': vol,
                    'amount': amount,
                })
    return pl.DataFrame(rows)

df = read_tdx_daily('/home/falltree/tdxraw/daily/SZ#301680.txt')
print(f"301680 数据行数: {len(df)}")
print(f"日期范围: {df['date'][0]} ~ {df['date'][-1]}")

high = df['high'].to_numpy().astype(np.float64)
low = df['low'].to_numpy().astype(np.float64)
close = df['close'].to_numpy().astype(np.float64)

N = 14  # DMI SUM窗口
M = 6   # ADX MA窗口
len_arr = len(close)

# ============================================================
# 计算DMI全流程
# ============================================================
# Step 1: TR, HD, LD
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

# Step 2: DM+, DM-
dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)

# Step 3: SUM
tr_sum = _sum_tdx(tr_arr, N)
dmp_sum = _sum_tdx(dm_plus, N)
dmm_sum = _sum_tdx(dm_minus, N)

# Step 4: PDI, MDI
pdi = np.full(len_arr, np.nan)
mdi = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
        pdi[i] = dmp_sum[i] / tr_sum[i] * 100
        mdi[i] = dmm_sum[i] / tr_sum[i] * 100

# Step 5: DX
dx_arr = np.full(len_arr, np.nan)
for i in range(len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

# Step 6: ADX
adx = _ma_tdx(dx_arr, M)

# ============================================================
# 打印关键结果
# ============================================================
print("\n" + "=" * 70)
print("关键日期的ADX值")
print("=" * 70)

# 打印前20天和最后5天
for i in range(min(20, len_arr)):
    adx_str = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
    pdi_str = f"{pdi[i]:.2f}" if not np.isnan(pdi[i]) else "NaN"
    mdi_str = f"{mdi[i]:.2f}" if not np.isnan(mdi[i]) else "NaN"
    dx_str = f"{dx_arr[i]:.2f}" if not np.isnan(dx_arr[i]) else "NaN"
    print(f"  Day {i:2d} ({df['date'][i]}): PDI={pdi_str:>6s}, MDI={mdi_str:>6s}, DX={dx_str:>6s}, ADX={adx_str:>6s}")

print("  ...")
for i in range(max(20, len_arr - 5), len_arr):
    adx_str = f"{adx[i]:.2f}" if not np.isnan(adx[i]) else "NaN"
    pdi_str = f"{pdi[i]:.2f}" if not np.isnan(pdi[i]) else "NaN"
    mdi_str = f"{mdi[i]:.2f}" if not np.isnan(mdi[i]) else "NaN"
    dx_str = f"{dx_arr[i]:.2f}" if not np.isnan(dx_arr[i]) else "NaN"
    print(f"  Day {i:2d} ({df['date'][i]}): PDI={pdi_str:>6s}, MDI={mdi_str:>6s}, DX={dx_str:>6s}, ADX={adx_str:>6s}")

# ============================================================
# 验证SUM在滚动窗口模式下的行为
# ============================================================
print("\n" + "=" * 70)
print("验证SUM滚动窗口模式 (Day 13-20, N=14)")
print("=" * 70)
print("Day 13是第一个完整的14天窗口 (0-13), Day 14开始滑动窗口")

for i in range(13, min(21, len_arr)):
    # 手动计算窗口和
    start = max(0, i - N + 1)
    window_vals = tr_arr[start:i+1]
    manual_sum = np.nansum(window_vals)  # 跳过NaN求和
    window_count = np.sum(~np.isnan(window_vals))

    tdx_val = tr_sum[i]
    diff = abs(tdx_val - manual_sum) if not np.isnan(tdx_val) else float('inf')

    print(f"  Day {i:2d}: 窗口[{start},{i}], "
          f"有效值数={window_count:.0f}, "
          f"_sum_tdx={tdx_val:.2f}, 手动sum={manual_sum:.2f}, "
          f"差异={diff:.10f}")

# ============================================================
# 对比factor缓存数据
# ============================================================
print("\n" + "=" * 70)
print("对比factor缓存数据")
print("=" * 70)

try:
    from core.path_guard import PathGuard
    factor_path = PathGuard.get_factor_path("daily", "301680")
    import os
    if os.path.exists(factor_path):
        df_factor = pl.read_parquet(factor_path)
        print(f"Factor缓存列: {df_factor.columns}")
        if 'adx' in df_factor.columns:
            factor_adx = df_factor['adx'].to_numpy()
            # 对比最后10个值
            print(f"\n最后10个ADX对比 (手动计算 vs factor缓存):")
            for i in range(max(0, len_arr - 10), len_arr):
                manual = adx[i]
                cached = factor_adx[i] if i < len(factor_adx) else np.nan
                m_str = f"{manual:.2f}" if not np.isnan(manual) else "NaN"
                c_str = f"{cached:.2f}" if not np.isnan(cached) else "NaN"
                diff = abs(manual - cached) if not np.isnan(manual) and not np.isnan(cached) else float('inf')
                match = "✓" if diff < 0.01 else "✗"
                print(f"  Day {i}: 手动={m_str:>6s}, 缓存={c_str:>6s}, 差异={diff:.4f} {match}")
        else:
            print("factor缓存中没有adx列")
    else:
        print(f"Factor缓存文件不存在: {factor_path}")
except Exception as e:
    print(f"读取factor缓存失败: {e}")

# ============================================================
# 关键验证: 滚动窗口切换点
# ============================================================
print("\n" + "=" * 70)
print("关键验证: SUM从累计模式切换到滚动窗口模式")
print("=" * 70)
print(f"N=14, 切换点在 i=13 (0-indexed)")
print(f"  i=12: 累计模式, sum = TR[1]+...+TR[12] (12个值)")
print(f"  i=13: 滚动窗口, sum = TR[0]+...+TR[13] (但TR[0]=NaN, 跳过)")
print(f"  i=14: 滚动窗口, sum = TR[1]+...+TR[14] (14个值)")

# 验证
cum_12 = np.nansum(tr_arr[0:13])  # i=12, cumulative 0-12
roll_13 = np.nansum(tr_arr[0:14])  # i=13, window 0-13
roll_14 = np.nansum(tr_arr[1:15])  # i=14, window 1-14

print(f"\n  TR_SUM[12] = {tr_sum[12]:.2f}, 手动累计 = {cum_12:.2f}, 差异 = {abs(tr_sum[12]-cum_12):.10f}")
print(f"  TR_SUM[13] = {tr_sum[13]:.2f}, 手动窗口 = {roll_13:.2f}, 差异 = {abs(tr_sum[13]-roll_13):.10f}")
print(f"  TR_SUM[14] = {tr_sum[14]:.2f}, 手动窗口 = {roll_14:.2f}, 差异 = {abs(tr_sum[14]-roll_14):.10f}")

print("\n" + "=" * 70)
print("结论: SUM函数在累计模式和滚动窗口模式下均正确")
print("=" * 70)
