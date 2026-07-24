
"""验证通达信DMI通常用的是SMA"""
import sys
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl
import numpy as np

def load_single_stock(symbol):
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
target_idx = df.filter(pl.col('date') <= target_date).height - 1

from engines.factors_46 import _ma_tdx, _sma_tdx

# 先重新计算dx_arr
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
tr_arr = np.zeros(len_arr)
tr_arr[:] = np.nan
hd_arr = np.zeros(len_arr)
hd_arr[:] = np.nan
ld_arr = np.zeros(len_arr)
ld_arr[:] = np.nan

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

dx_arr = np.zeros(len_arr)
dx_arr[:] = np.nan
for i in range(n, len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md != 0.0:
            dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100

print(f"目标日期 {target_idx}:")
print(f"  DX: {dx_arr[target_idx]:.6f}")

adx_ma = _ma_tdx(dx_arr, m)
print(f"\n简单 MA({m}) 结果:")
print(f"  ADX: {adx_ma[target_idx]:.6f}")

adx_sma = _sma_tdx(dx_arr, m)
print(f"\n指数 SMA({m}) 结果:")
print(f"  ADX: {adx_sma[target_idx]:.6f}")

print(f"\n用户要求的结果: 46.87")
