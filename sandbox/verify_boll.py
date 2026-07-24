#!/usr/bin/env python3
"""
验证布林带因子 - 全新股票
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from core.path_guard import PathGuard


def compute_bollinger_single(close_arr, window=20, std_mult=2):
    """计算单只股票的布林带因子"""
    n = len(close_arr)
    mid = np.zeros(n)
    ub = np.zeros(n)
    lb = np.zeros(n)
    mid[:] = np.nan
    ub[:] = np.nan
    lb[:] = np.nan

    for i in range(window - 1, n):
        sum_val = 0.0
        count = 0
        for j in range(window):
            idx = i - window + 1 + j
            val = close_arr[idx]
            if not np.isnan(val):
                sum_val += val
                count += 1
        if count < window:
            continue
        mean_val = sum_val / count

        sum_sq = 0.0
        for j in range(window):
            idx = i - window + 1 + j
            val = close_arr[idx]
            if not np.isnan(val):
                diff = val - mean_val
                sum_sq += diff * diff

        var_val = sum_sq / (count - 1) if count > 1 else 0
        std_val = np.sqrt(var_val)

        mid[i] = mean_val
        ub[i] = mean_val + std_mult * std_val
        lb[i] = mean_val - std_mult * std_val

    bb = np.where((ub - lb) != 0, (close_arr - lb) / (ub - lb), np.nan)
    band_width = np.where(mid != 0, (ub - lb) / mid * 100, np.nan)

    return mid, ub, lb, bb, band_width


def compute_bollinger(df, window=20, std_mult=2):
    """计算布林带因子 - 按symbol分组计算"""
    result = df.clone()

    mid_arr = np.zeros(len(df))
    mid_arr[:] = np.nan
    ub_arr = np.zeros(len(df))
    ub_arr[:] = np.nan
    lb_arr = np.zeros(len(df))
    lb_arr[:] = np.nan
    bb_arr = np.zeros(len(df))
    bb_arr[:] = np.nan
    band_width_arr = np.zeros(len(df))
    band_width_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        close_arr = symbol_df['close'].to_numpy()

        mid, ub, lb, bb, band_width = compute_bollinger_single(close_arr, window, std_mult)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        mid_arr[symbol_indices] = mid
        ub_arr[symbol_indices] = ub
        lb_arr[symbol_indices] = lb
        bb_arr[symbol_indices] = bb
        band_width_arr[symbol_indices] = band_width

    return result.with_columns([
        pl.Series("mb", mid_arr),
        pl.Series("ub", ub_arr),
        pl.Series("lb", lb_arr),
        pl.Series("bb", bb_arr),
        pl.Series("band_width", band_width_arr),
    ])


print("=" * 160)
print(" " * 65 + "布林带因子验证（全新股票）")
print("=" * 160)
print()

# 读取数据
print("[1/4] 读取日线数据...")

data_files = []

# 2021年（需要足够窗口）
for year in [2021]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2022年
for year in [2022]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2023年
for year in [2023]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2024年
for year in [2024]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))

dfs = []
existing_count = 0
for file in data_files:
    if os.path.exists(file):
        existing_count += 1
        dfs.append(pl.read_parquet(file))

print(f"找到的数据文件数: {existing_count}/{len(data_files)}")
print(f"总数据行数: {len(pl.concat(dfs)) if dfs else 0}")
print()

# 选择全新股票（从未验证过的）
# 已验证过的股票：000001,000002,000004,000005,000007,000008,000009,000010,000011,000012,000014,000063
# 600000,600001,600004,600005,600006,600007,600008,600009,600010,600012,600015
print("[2/4] 选择全新股票...")
selected_symbols = ['000016', '600018']
print(f"选中全新股票: {selected_symbols}")
print("  - 000016 (深圳): 深康佳A")
print("  - 600018 (上海): 上港集团")
print()

# 筛选
if dfs:
    df = pl.concat(dfs)
    df = df.sort(["symbol", "date"])
    df = df.filter(pl.col('symbol').is_in(selected_symbols))
    print(f"筛选后行数: {len(df)}")
    print()

    # 检查数据长度
    for symbol in selected_symbols:
        symbol_data = df.filter(pl.col('symbol') == symbol)
        print(f"{symbol} 数据行数: {len(symbol_data)}")
        if len(symbol_data) > 0:
            print(f"{symbol} 日期范围: {symbol_data['date'].min()} 到 {symbol_data['date'].max()}")
    print()

    # 计算布林带
    print("[3/4] 计算布林带因子...")
    result = compute_bollinger(df)
    print("计算完成")
    print()

    # 显示结果
    print("[4/4] 显示结果...")
    print()
    print("=" * 160)
    header = "市场        股票代码     日期              mb                  ub                  lb                  bb                  band_width"
    print(header)
    print("-" * 160)

    # 选择两个间隔2年以上的交易日（2022年以后）
    # 2022年5月和2024年8月（间隔2年3个月）
    for symbol in selected_symbols:
        market = "深圳"
        if symbol.startswith('6'):
            market = "上海"

        symbol_data = result.filter(pl.col('symbol') == symbol)

        # 第一个日期：2022年5月
        date_1 = symbol_data.filter((pl.col('date').dt.year() == 2022) & (pl.col('date').dt.month() == 5)).sort('date')
        if len(date_1) > 0:
            t_date = date_1['date'][0]
            row = date_1.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['mb']:<20.4f} {r['ub']:<20.4f} {r['lb']:<20.4f} {r['bb']:<20.6f} {r['band_width']:<15.4f}")

        # 第二个日期：2024年8月（与2022年5月间隔2年3个月）
        date_2 = symbol_data.filter((pl.col('date').dt.year() == 2024) & (pl.col('date').dt.month() == 8)).sort('date')
        if len(date_2) > 0:
            t_date = date_2['date'][0]
            row = date_2.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['mb']:<20.4f} {r['ub']:<20.4f} {r['lb']:<20.4f} {r['bb']:<20.6f} {r['band_width']:<15.4f}")

    print("=" * 160)
else:
    print("错误: 没有找到任何数据文件!")
