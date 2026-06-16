
import sys
sys.path.insert(0, '.')
import polars as pl
import numpy as np

def ma_tdx(arr, n):
    """简单移动平均"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(n-1, len(arr)):
        valid = True
        sum_val = 0.0
        for j in range(n):
            if np.isnan(arr[i-j]):
                valid = False
                break
            sum_val += arr[i-j]
        if valid:
            result[i] = sum_val / n
    return result

def sma_tdx(arr, n, m=1):
    """SMA平滑移动平均 - 通达信标准"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    result[0] = arr[0] if not np.isnan(arr[0]) else np.nan
    for i in range(1, len(arr)):
        if np.isnan(arr[i]) or np.isnan(result[i-1]):
            continue
        result[i] = (arr[i] * m + result[i-1] * (n - m)) / n
    return result

def ref_tdx(arr, n):
    """REF引用前n天"""
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(n, len(arr)):
        result[i] = arr[i-n]
    return result

# 加载300595的完整数据
raw_files = []
import glob
for f in sorted(glob.glob("storage/raw/min60/year=*/month=*/data.parquet")):
    df_raw = pl.read_parquet(f)
    df_target = df_raw.filter(pl.col('stock_code') == "300595")
    if len(df_target) >0:
        raw_files.append(df_target)
df_raw_all = pl.concat(raw_files).sort('datetime')
high_arr = df_raw_all['high'].to_numpy()
low_arr = df_raw_all['low'].to_numpy()
close_arr = df_raw_all['close'].to_numpy()
datetime_arr = df_raw_all['datetime'].to_list()

print("="*80)
print("📊 300595 - 2026-04-28 附近 DMI 手动计算")
print("="*80)
print()

# 手动一步步计算
n=14
m=6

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

print(f"  计算TR、HD、LD...")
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

print(f"  计算DMP、DMM、PDI、MDI...")
for i in range(n, len_arr):
    tr_sum =0.0
    dm_plus_sum=0.0
    dm_minus_sum=0.0
    valid = True
    for j in range(n):
        idx = i-j
        if np.isnan(tr_arr[idx]) or np.isnan(hd_arr[idx]) or np.isnan(ld_arr[idx]):
            valid = False
            break
        tr_sum += tr_arr[idx]
        hd = hd_arr[idx]
        ld = ld_arr[idx]
        if hd > 0 and hd > ld:
            dm_plus_sum += hd
        if ld >0 and ld > hd:
            dm_minus_sum += ld
    if not valid or tr_sum == 0.0:
        continue
    pdi[i] = dm_plus_sum / tr_sum *100
    mdi[i] = dm_minus_sum / tr_sum *100

print(f"  计算DX...")
dx_arr = np.zeros(len_arr)
dx_arr[:] = np.nan
for i in range(n, len_arr):
    if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
        pd_md = pdi[i] + mdi[i]
        if pd_md !=0:
            dx_arr[i] = abs(pdi[i] - mdi[i])/pd_md *100

print(f"  计算ADX (SMA)...")
adx1 = ma_tdx(dx_arr, m) # 先用MA（原来的）
adx2 = sma_tdx(dx_arr, m,1) # 再用SMA（可能的正确版本）

print()
print("  2026-04-28 及其前后的结果：")
print()
for idx, dt in enumerate(datetime_arr):
    if len(str(dt))>=10 and '2026-04-2' in str(dt):
        if idx >= len(pdi) or idx >= len(mdi) or idx >= len(adx1) or idx >= len(adx2):
            continue
        if np.isnan(pdi[idx]) and np.isnan(mdi[idx]) and np.isnan(adx1[idx]) and np.isnan(adx2[idx]):
            continue
            
        print(f"  时间：{dt}")
        print(f"    PDI  : {pdi[idx]:10.4f}")
        print(f"    MDI  : {mdi[idx]:10.4f}")
        print(f"    DX   : {dx_arr[idx]:10.4f}")
        print(f"    ADX1 (MA): {adx1[idx]:10.4f}")
        print(f"    ADX2 (SMA): {adx2[idx]:10.4f}")
        print()
