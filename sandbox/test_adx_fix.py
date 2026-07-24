
import polars as pl
import numpy as np
from datetime import datetime, date
from core.tdx import tdx_sum, tdx_sma, tdx_ref

def compute_dmi_single_fixed(high_arr, low_arr, close_arr, n=14, m=6):
    """修复后的DMI/ADX计算"""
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
    
    ref_high_arr = tdx_ref(high_arr, 1)
    ref_low_arr = tdx_ref(low_arr, 1)
    ref_close_arr = tdx_ref(close_arr, 1)
    
    for i in range(1, len_arr):
        ref_high = ref_high_arr[i]
        ref_low = ref_low_arr[i]
        ref_close = ref_close_arr[i]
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
    
    tr_sum = tdx_sum(tr_arr, n)
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dmp_sum = tdx_sum(dm_plus, n)
    dmm_sum = tdx_sum(dm_minus, n)
    
    for i in range(len_arr):
        if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
            pdi[i] = dmp_sum[i] / tr_sum[i] * 100
            mdi[i] = dmm_sum[i] / tr_sum[i] * 100
    
    dx_arr = np.zeros(len_arr)
    dx_arr[:] = np.nan
    for i in range(len_arr):
        if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
            pd_md = pdi[i] + mdi[i]
            if pd_md != 0.0:
                dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100
    
    # 使用递归SMA计算ADX（修复后的关键变化）
    adx = tdx_sma(dx_arr, m, 1)
    
    return pdi, mdi, adx

# 测试修复后的ADX计算
print('=== ADX修复测试 ===')
print('-' * 50)

# 读取多个月份的60分钟原始数据
dec_df = pl.read_parquet('storage/raw/min60/year=2025/month=12/data.parquet')
jan_df = pl.read_parquet('storage/raw/min60/year=2026/month=01/data.parquet')

# 合并数据
full_df = pl.concat([dec_df, jan_df])
full_df = full_df.filter(pl.col('symbol') == '600172')
full_df = full_df.sort('datetime')

print(f'总数据点数: {full_df.shape[0]}')
print(f'时间范围: {full_df["datetime"].min()} 到 {full_df["datetime"].max()}')

# 获取2026-01-05的数据索引
target_date = date(2026, 1, 5)

# 获取足够的历史数据（至少30个周期）
# 找到2026-01-05第一个时间点的索引
first_target_idx = -1
datetimes = full_df['datetime'].to_list()
for i, dt in enumerate(datetimes):
    if dt.date() == target_date:
        first_target_idx = i
        break

print(f'\\n2026-01-05第一个数据索引: {first_target_idx}')

# 获取足够的历史数据
if first_target_idx >= 50:
    start_idx = first_target_idx - 50  # 取50个历史数据点
else:
    start_idx = 0

test_data = full_df.slice(start_idx, 60)  # 取60个数据点
print(f'测试数据范围: {test_data["datetime"].min()} 到 {test_data["datetime"].max()}')

high_full = test_data['high'].to_numpy()
low_full = test_data['low'].to_numpy()
close_full = test_data['close'].to_numpy()

pdi, mdi, adx = compute_dmi_single_fixed(high_full, low_full, close_full)

# 获取2026-01-05的数据索引（相对于test_data）
test_datetimes = test_data['datetime'].to_list()
print(f'\\n=== 2026-01-05 ADX计算结果 ===')
print(f'{"时间":<10} {"ADX":<8} {"预期值":<8} {"差异":<8}')
print('-' * 40)

expected = {
    '10:30': 92.23,
    '11:30': 86.36,
    '14:00': 79.55,
    '15:00': 72.14
}

for i, dt in enumerate(test_datetimes):
    if dt.date() == target_date:
        time_str = dt.strftime('%H:%M')
        adx_val = adx[i]
        exp_val = expected.get(time_str, None)
        if exp_val is not None:
            if np.isnan(adx_val):
                print(f'{time_str:<10} {"nan":<8} {exp_val:<8.2f} {"nan":<8} ❌')
            else:
                diff = abs(adx_val - exp_val)
                status = '✅' if diff < 5 else '⚠️'
                print(f'{time_str:<10} {adx_val:<8.2f} {exp_val:<8.2f} {diff:<8.2f} {status}')
        else:
            print(f'{time_str:<10} {adx_val:<8.2f} {"-":<8} {"-":<8}')

print(f'\\n=== 修复说明 ===')
print('问题原因：ADX计算使用了简单MA而非递归SMA')
print('修复方案：将 tdx_ma(dx_arr, m) 改为 tdx_sma(dx_arr, m, 1)')
print('公式变化：递归SMA(DX,6,1) = (1*DX + 5*SMA_prev) / 6')

# 输出最后几个ADX值看看计算是否正常
print(f'\\n=== 最后10个ADX值（验证计算是否正常）===')
for i in range(-10, 0):
    dt = test_datetimes[i]
    adx_val = adx[i]
    print(f'{dt.strftime("%Y-%m-%d %H:%M")}: {adx_val:.2f}')
