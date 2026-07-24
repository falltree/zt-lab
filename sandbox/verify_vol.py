#!/usr/bin/env python3
"""
验证VOL因子 - 全新股票
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.tdx import tdx_ma


def compute_vol_single(vol_arr):
    """计算单只股票的VOL因子"""
    vol = vol_arr
    mavol5 = tdx_ma(vol_arr, 5)
    mavol35 = tdx_ma(vol_arr, 35)
    return vol, mavol5, mavol35


def compute_vol(df):
    """计算VOL因子 - 按symbol分组计算"""
    result = df.clone()

    vol_arr = np.zeros(len(df))
    vol_arr[:] = np.nan
    mavol5_arr = np.zeros(len(df))
    mavol5_arr[:] = np.nan
    mavol35_arr = np.zeros(len(df))
    mavol35_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        volume_arr = symbol_df['volume'].to_numpy()

        vol, mavol5, mavol35 = compute_vol_single(volume_arr)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        vol_arr[symbol_indices] = vol
        mavol5_arr[symbol_indices] = mavol5
        mavol35_arr[symbol_indices] = mavol35

    return result.with_columns([
        pl.Series("vol", vol_arr),
        pl.Series("mavol5", mavol5_arr),
        pl.Series("mavol35", mavol35_arr),
    ])


print("=" * 140)
print(" " * 55 + "VOL 因子验证（全新股票）")
print("=" * 140)
print()

# 读取数据
print("[1/4] 读取日线数据...")

data_files = []

# 2018年（需要足够窗口）
for year in [2018]:
    for month in range(1, 13):
        data_files.append(PathGuard.get_raw_path("daily", year=year, month=month))
# 2019年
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
# 已验证过的股票：000001,000002,000004,000005,000007,000008,000009,000010,000011,000012,000063
# 600000,600001,600004,600005,600006,600007,600008,600009,600010
print("[2/4] 选择全新股票...")
selected_symbols = ['000014', '600012']
print(f"选中全新股票: {selected_symbols}")
print("  - 000014 (深圳): 沙河股份")
print("  - 600012 (上海): 皖通高速")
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

    # 计算VOL
    print("[3/4] 计算VOL...")
    result = compute_vol(df)
    print("计算完成")
    print()

    # 显示结果
    print("[4/4] 显示结果...")
    print()
    print("=" * 140)
    header = "市场        股票代码     日期              vol                  mavol5               mavol35"
    print(header)
    print("-" * 140)

    # 选择两个间隔2年以上的交易日
    # 2020年6月和2022年10月（间隔2年4个月）
    for symbol in selected_symbols:
        market = "深圳"
        if symbol.startswith('6'):
            market = "上海"

        symbol_data = result.filter(pl.col('symbol') == symbol)

        # 第一个日期：2020年6月
        date_1 = symbol_data.filter((pl.col('date').dt.year() == 2020) & (pl.col('date').dt.month() == 6)).sort('date')
        if len(date_1) > 0:
            t_date = date_1['date'][0]
            row = date_1.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['vol']:<20.2f} {r['mavol5']:<20.2f} {r['mavol35']:<20.2f}")

        # 第二个日期：2022年10月
        date_2 = symbol_data.filter((pl.col('date').dt.year() == 2022) & (pl.col('date').dt.month() == 10)).sort('date')
        if len(date_2) > 0:
            t_date = date_2['date'][0]
            row = date_2.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['vol']:<20.2f} {r['mavol5']:<20.2f} {r['mavol35']:<20.2f}")

    print("=" * 140)
else:
    print("错误: 没有找到任何数据文件!")
