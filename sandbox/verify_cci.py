#!/usr/bin/env python3
"""
验证CCI因子 - 全新股票
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from core.path_guard import PathGuard


def compute_cci_single(high_arr, low_arr, close_arr, n=14):
    """计算单只股票的CCI因子"""
    len_arr = len(close_arr)
    result = np.zeros(len_arr)
    result[:] = np.nan

    for i in range(n - 1, len_arr):
        h = high_arr[i]
        l = low_arr[i]
        c = close_arr[i]
        if np.isnan(h) or np.isnan(l) or np.isnan(c):
            continue
        typ = (h + l + c) / 3.0

        sum_val = 0.0
        count = 0
        valid = True
        for j in range(n):
            idx = i - n + 1 + j
            wh = high_arr[idx]
            wl = low_arr[idx]
            wc = close_arr[idx]
            if np.isnan(wh) or np.isnan(wl) or np.isnan(wc):
                valid = False
                break
            sum_val += (wh + wl + wc) / 3.0
            count += 1
        if not valid or count < n:
            continue

        ma = sum_val / count

        adev_sum = 0.0
        for j in range(n):
            idx = i - n + 1 + j
            wh = high_arr[idx]
            wl = low_arr[idx]
            wc = close_arr[idx]
            adev_sum += abs((wh + wl + wc) / 3.0 - ma)

        adev = adev_sum / n
        if adev != 0:
            result[i] = (typ - ma) / (0.015 * adev)

    return result


def compute_cci(df, n=14):
    """计算CCI因子 - 按symbol分组计算"""
    result = df.clone()

    cci_arr = np.zeros(len(df))
    cci_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()
        close_arr = symbol_df['close'].to_numpy()

        cci = compute_cci_single(high_arr, low_arr, close_arr, n)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        cci_arr[symbol_indices] = cci

    return result.with_columns([pl.Series("cci", cci_arr)])


print("=" * 120)
print(" " * 50 + "CCI 因子验证（全新股票）")
print("=" * 120)
print()

# 读取数据
print("[1/4] 读取日线数据...")

data_files = []

# 2019年（需要14天窗口）
for year in [2019]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2020年
for year in [2020]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2021年
for year in [2021]:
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

# 选择全新股票（从未验证过的，且有完整2020-2024年数据）
# 已验证过的股票：000001,000002,000004,000005,000007,000008,000009,000063,600000,600001,600004,600005,600006,600007
print("[2/4] 选择全新股票...")
selected_symbols = ['000011', '600009']
print(f"选中全新股票: {selected_symbols}")
print("  - 000011 (深圳): 深物业A")
print("  - 600009 (上海): 上海机场")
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

    # 计算CCI
    print("[3/4] 计算CCI...")
    result = compute_cci(df)
    print("计算完成")
    print()

    # 显示结果
    print("[4/4] 显示结果...")
    print()
    print("=" * 100)
    header = "市场        股票代码     日期              cci"
    print(header)
    print("-" * 100)

    for symbol in selected_symbols:
        market = "深圳"
        if symbol.startswith('6'):
            market = "上海"

        # 2021年1月第一个交易日
        symbol_data = result.filter(pl.col('symbol') == symbol)
        date_2021 = symbol_data.filter((pl.col('date').dt.year() == 2021) & (pl.col('date').dt.month() == 1)).sort('date')
        if len(date_2021) > 0:
            t_date = date_2021['date'][0]
            row = date_2021.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['cci']:<20.6f}")

        # 2024年1月第一个交易日
        date_2024 = symbol_data.filter((pl.col('date').dt.year() == 2024) & (pl.col('date').dt.month() == 1)).sort('date')
        if len(date_2024) > 0:
            t_date = date_2024['date'][0]
            row = date_2024.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['cci']:<20.6f}")

    print("=" * 100)
else:
    print("错误: 没有找到任何数据文件!")
