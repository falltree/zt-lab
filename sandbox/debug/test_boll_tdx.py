#!/usr/bin/env python3
"""
使用通达信数据验证BOLL因子计算
"""
import polars as pl
import numpy as np

def compute_bollinger(close_arr, window=20, std_mult=2):
    """计算布林带"""
    n = len(close_arr)
    mid = np.zeros(n)
    ub = np.zeros(n)
    lb = np.zeros(n)
    mid[:] = np.nan
    ub[:] = np.nan
    lb[:] = np.nan

    for i in range(window - 1, n):
        window_data = close_arr[i-window+1:i+1]
        if np.any(np.isnan(window_data)):
            continue
        mean_val = np.mean(window_data)
        std_val = np.std(window_data, ddof=1)
        
        mid[i] = mean_val
        ub[i] = mean_val + std_mult * std_val
        lb[i] = mean_val - std_mult * std_val

    return mid, ub, lb

# 读取工商银行的日线数据
df_raw = pl.read_parquet('/home/falltree/zt-lab/storage/raw/daily/year=2023/month=01/data.parquet')
df_raw = df_raw.filter(df_raw['symbol'] == '601398').sort('date')

# 获取完整的close数据（需要包含之前月份的数据用于warmup）
# 读取2022年12月的数据
df_raw_prev = pl.read_parquet('/home/falltree/zt-lab/storage/raw/daily/year=2022/month=12/data.parquet')
df_raw_prev = df_raw_prev.filter(df_raw_prev['symbol'] == '601398').sort('date')

# 合并数据
df_combined = pl.concat([df_raw_prev, df_raw]).sort('date')

close_arr = df_combined['close'].to_numpy()
dates = df_combined['date'].to_list()

# 计算布林带
mid, ub, lb = compute_bollinger(close_arr)

print("【工商银行 (601398) BOLL因子验证】")
print("=" * 70)
print(f"{'日期':<12} {'因子类型':<8} {'通达信':>10} {'计算值':>10} {'差异':>10}")
print("=" * 70)

# 验证2023-01-03
target_date_str = '2023-01-03'
for i, dt in enumerate(dates):
    if dt.strftime('%Y-%m-%d') == target_date_str:
        print(f"{target_date_str:<12} mb       {3.06:>10.2f} {mid[i]:>10.2f} {mid[i]-3.06:>10.4f}")
        print(f"{'':<12} ub       {3.11:>10.2f} {ub[i]:>10.2f} {ub[i]-3.11:>10.4f}")
        print(f"{'':<12} lb       {3.00:>10.2f} {lb[i]:>10.2f} {lb[i]-3.00:>10.4f}")
        break

print()

# 验证2026-01-06
df_raw_2026 = pl.read_parquet('/home/falltree/zt-lab/storage/raw/daily/year=2026/month=01/data.parquet')
df_raw_2026 = df_raw_2026.filter(df_raw_2026['symbol'] == '601398').sort('date')

df_raw_2025_12 = pl.read_parquet('/home/falltree/zt-lab/storage/raw/daily/year=2025/month=12/data.parquet')
df_raw_2025_12 = df_raw_2025_12.filter(df_raw_2025_12['symbol'] == '601398').sort('date')

df_combined_2026 = pl.concat([df_raw_2025_12, df_raw_2026]).sort('date')
close_arr_2026 = df_combined_2026['close'].to_numpy()
dates_2026 = df_combined_2026['date'].to_list()

mid_2026, ub_2026, lb_2026 = compute_bollinger(close_arr_2026)

target_date_str_2026 = '2026-01-06'
for i, dt in enumerate(dates_2026):
    if dt.strftime('%Y-%m-%d') == target_date_str_2026:
        print(f"{target_date_str_2026:<12} mb       {7.69:>10.2f} {mid_2026[i]:>10.2f} {mid_2026[i]-7.69:>10.4f}")
        print(f"{'':<12} ub       {7.80:>10.2f} {ub_2026[i]:>10.2f} {ub_2026[i]-7.80:>10.4f}")
        print(f"{'':<12} lb       {7.58:>10.2f} {lb_2026[i]:>10.2f} {lb_2026[i]-7.58:>10.4f}")
        break

print("\n✅ 验证完成")
