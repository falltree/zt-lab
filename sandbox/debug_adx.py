
"""详细调试adx和zl12计算"""
import sys
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl
import numpy as np

def load_single_stock(symbol):
    """加载单个股票的所有数据"""
    raw_path = PathGuard.get_raw_path('daily')
    dfs = []
    
    for year_dir in sorted(raw_path.glob('year=*')):
        for month_dir in sorted(year_dir.glob('month=*')):
            data_file = month_dir / 'data.parquet'
            if data_file.exists():
                df_month = pl.read_parquet(data_file)
                df_month = df_month.filter(pl.col('symbol') == symbol)
                if len(df_month) > 0:
                    dfs.append(df_month)
    
    if not dfs:
        raise ValueError(f"没有找到股票 {symbol} 的数据")
    
    df = pl.concat(dfs, rechunk=True)
    df = df.sort(['date'])
    return df

symbol = '600000'
target_date = date(2025, 1, 2)

df = load_single_stock(symbol)
print(f"加载了 {len(df)} 条数据")

# 找到目标日期索引
target_idx = df.filter(pl.col('date') <= target_date).height - 1
print(f"目标日期索引: {target_idx}")
print(f"目标日期: {df['date'][target_idx]}")

# 复制各个函数到这里进行调试
from engines.factors_46 import _ma_tdx, _sma_tdx, _llv_tdx, _hhv_tdx, _ref_tdx, _sum_tdx
from engines.factors_46 import _zlcc_dt

print(f"\n" + "="*80)
print(f"调试 adx 计算")
print("="*80)

# 完整地手动计算dmi和adx
high_arr = df['high'].to_numpy()
low_arr = df['low'].to_numpy()
close_arr = df['close'].to_numpy()
n = 14
m = 6

len_arr = len(close_arr)
pdi = np.zeros(len_arr)
pdi[:] = np.nan
mdi = np.zeros(len_arr)
mdi[:] = np.nan
adx = np.zeros(len_arr)
adx[:] = np.nan

tr_arr = np.zeros(len_arr)
tr_arr[:] = np.nan
hd_arr = np.zeros(len_arr)
hd_arr[:] = np.nan
ld_arr = np.zeros(len_arr)
ld_arr[:] = np.nan

print(f"\n计算 TR, HD, LD...")
for i in range(1, len_arr):
    ref_high = high_arr[i-1]
    ref_low = low_arr[i-1]
    ref_close = close_arr[i-1]
    if np.isnan(ref_high) or np.isnan(ref_low) or np.isnan(ref_close):
        continue
    tr1 = high_arr[i] - low_arr[i]
    tr2 = abs(high_arr[i] - ref_close)
    tr3 = abs(low_arr[i] - ref_close)
    tr_arr[i] = max(tr1, max(tr2, tr3))
    
    hd = high_arr[i] - ref_high
    ld = ref_low - low_arr[i]
    hd_arr[i] = hd
    ld_arr[i] = ld

print(f"\n计算 PDI 和 MDI...")
for i in range(n, len_arr):
    tr_sum = 0.0
    dm_plus_sum = 0.0
    dm_minus_sum = 0.0
    valid = True
    
    for j in range(n):
        idx = i - j
        if np.isnan(tr_arr[idx]) or np.isnan(hd_arr[idx]) or np.isnan(ld_arr[idx]):
            valid = False
            break
        tr_sum += tr_arr[idx]
        hd = hd_arr[idx]
        ld = ld_arr[idx]
        if hd > 0 and hd > ld:
            dm_plus_sum += hd
        if ld > 0 and ld > hd:
            dm_minus_sum += ld
    
    if not valid or tr_sum == 0.0:
        continue
    
    pdi[i] = dm_plus_sum / tr_sum * 100
    mdi[i] = dm_minus_sum / tr_sum * 100

print(f"\n计算 DX 和 ADX...")
dx_arr = np.zeros(len_arr)
dx_arr[:] = np.nan
for i in range(n, len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

print(f"\n  目标日期 {target_idx}:")
print(f"    PDI: {pdi[target_idx]:.6f}")
print(f"    MDI: {mdi[target_idx]:.6f}")
print(f"    DX: {dx_arr[target_idx]:.6f}")

adx = _ma_tdx(dx_arr, m)
print(f"    ADX (MA): {adx[target_idx]:.6f}")

# 检查一下DX的最近几天的值
print(f"\n最近几天的DX值:")
for i in range(max(0, target_idx-10), target_idx+1):
    d = df['date'][i]
    print(f"  {d}: {dx_arr[i]:.6f}")

# 打印一下最近几天的MA(6)计算过程
print(f"\n手动计算 ADX 的 MA(6):")
dx_vals = []
for j in range(0, 6):
    idx = target_idx - j
    if idx >= 0:
        d = df['date'][idx]
        val = dx_arr[idx]
        dx_vals.append(val)
        print(f"  {d} ({idx}): {val:.6f}")

if len(dx_vals) == 6:
    manual_adx = sum(dx_vals) / 6
    print(f"  手动计算 MA(6): {manual_adx:.6f}")

print(f"\n" + "="*80)
print(f"调试 zl12 计算")
print("="*80)

open_arr = df['open'].to_numpy()
amount_arr = df['amount'].to_numpy()

dt = _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr)
zl12_arr = _sum_tdx(dt, 250)

print(f"目标日期 zl12: {zl12_arr[target_idx]:.2f}")

# 手动计算
print(f"\n手动累加250天:")
manual_sum = 0
for j in range(0, 250):
    idx = target_idx - j
    if idx >= 0:
        val = dt[idx]
        manual_sum += val

print(f"  手动累加: {manual_sum:.2f}")
print(f"  差异: {abs(manual_sum - zl12_arr[target_idx]):.2f}")
