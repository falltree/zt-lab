#!/usr/bin/env python3
"""
验证日线BOLL因子计算是否正确
"""
import polars as pl
import numpy as np

def compute_bollinger_manual(close_arr, window=20, std_mult=2):
    """手动计算布林带（模拟通达信算法）"""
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

# 从日线raw数据读取一只股票的数据
df_raw = pl.read_parquet('/home/falltree/zt-lab/storage/raw/daily/year=2026/month=01/data.parquet')
df_raw = df_raw.filter(df_raw['symbol'] == '600000').sort('date')

# 从日线因子缓存读取BOLL因子
df_factor = pl.read_parquet('/home/falltree/zt-lab/storage/factors/daily/year=2026/month=01/data.parquet')
df_factor = df_factor.filter(df_factor['symbol'] == '600000').sort('date')

# 获取收盘价数据
close_arr = df_raw['close'].to_numpy()
dates = df_raw['date'].to_list()

# 手动计算布林带
mid_manual, ub_manual, lb_manual = compute_bollinger_manual(close_arr)

# 获取因子缓存中的布林带
factor_dict = df_factor.to_dicts()

print("【日线BOLL因子对比验证】")
print("股票: 600000 浦发银行")
print("日期: 2026-01-05")
print("-" * 70)
print(f"{'指标':<10} {'因子缓存':>15} {'手动计算':>15} {'差异':>10}")
print("-" * 70)

# 找到2026-01-05的数据
target_date = None
for row in df_factor.to_dicts():
    if row['date'].strftime('%Y-%m-%d') == '2026-01-05':
        target_date = row['date']
        factor_mb = row['mb']
        factor_ub = row['ub']
        factor_lb = row['lb']
        break

if target_date:
    # 找到对应的数组索引
    arr_idx = dates.index(target_date)
    
    print(f"日期索引: {arr_idx}")
    print(f"close值: {close_arr[arr_idx]:.4f}")
    print(f"mb (中轨): {factor_mb:>15.4f} {mid_manual[arr_idx]:>15.4f} {factor_mb - mid_manual[arr_idx]:>10.4f}")
    print(f"ub (上轨): {factor_ub:>15.4f} {ub_manual[arr_idx]:>15.4f} {factor_ub - ub_manual[arr_idx]:>10.4f}")
    print(f"lb (下轨): {factor_lb:>15.4f} {lb_manual[arr_idx]:>15.4f} {factor_lb - lb_manual[arr_idx]:>10.4f}")
    
    # 显示计算窗口内的数据
    print(f"\n计算窗口 (20天):")
    window_data = close_arr[arr_idx-19:arr_idx+1]
    for i, val in enumerate(window_data):
        print(f"  [{i+1}] {val:.4f}")
    print(f"窗口均值: {np.mean(window_data):.4f}")
    print(f"窗口标准差: {np.std(window_data, ddof=1):.4f}")
else:
    print("未找到目标日期数据")

print("\n✅ 对比完成")
