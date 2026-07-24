#!/usr/bin/env python3
"""
验证ADTM因子 - 全新股票
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.tdx import tdx_ref, tdx_sum


def compute_adtm_single(open_arr, high_arr, low_arr, n=23, m=8):
    """计算单只股票的ADTM因子"""
    open_ref1 = tdx_ref(open_arr, 1)
    dtm = np.where(open_arr <= open_ref1, 0.0, np.maximum(high_arr - open_arr, open_arr - open_ref1))
    dbm = np.where(open_arr >= open_ref1, 0.0, np.maximum(open_arr - low_arr, open_ref1 - open_arr))
    stm = tdx_sum(dtm, n)
    sbm = tdx_sum(dbm, n)
    adtm = np.where(stm != sbm,
                   np.where(stm > sbm, (stm - sbm) / stm, (stm - sbm) / sbm),
                   0.0)
    return adtm


def compute_adtm(df, n=23, m=8):
    """计算ADTM因子 - 按symbol分组计算"""
    result = df.clone()

    adtm_arr = np.zeros(len(df))
    adtm_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        open_arr = symbol_df['open'].to_numpy()
        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()

        adtm = compute_adtm_single(open_arr, high_arr, low_arr, n, m)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        adtm_arr[symbol_indices] = adtm

    return result.with_columns([pl.Series("adtm", adtm_arr)])


print("=" * 120)
print(" " * 50 + "ADTM 因子验证（全新股票）")
print("=" * 120)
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
# 已验证过的股票：000001,000002,000004,000005,000007,000008,000009,000010,000011,000063
# 600000,600001,600004,600005,600006,600007,600008,600009
print("[2/4] 选择全新股票...")
selected_symbols = ['000012', '600010']
print(f"选中全新股票: {selected_symbols}")
print("  - 000012 (深圳): 深南电A")
print("  - 600010 (上海): 草原英才")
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

    # 计算ADTM
    print("[3/4] 计算ADTM...")
    result = compute_adtm(df)
    print("计算完成")
    print()

    # 显示结果
    print("[4/4] 显示结果...")
    print()
    print("=" * 100)
    header = "市场        股票代码     日期              adtm"
    print(header)
    print("-" * 100)

    # 选择两个间隔2年以上的交易日
    # 2020年1月和2022年6月（间隔2年5个月）
    for symbol in selected_symbols:
        market = "深圳"
        if symbol.startswith('6'):
            market = "上海"

        symbol_data = result.filter(pl.col('symbol') == symbol)

        # 第一个日期：2020年1月
        date_1 = symbol_data.filter((pl.col('date').dt.year() == 2020) & (pl.col('date').dt.month() == 1)).sort('date')
        if len(date_1) > 0:
            t_date = date_1['date'][0]
            row = date_1.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['adtm']:<20.6f}")

        # 第二个日期：2022年6月
        date_2 = symbol_data.filter((pl.col('date').dt.year() == 2022) & (pl.col('date').dt.month() == 6)).sort('date')
        if len(date_2) > 0:
            t_date = date_2['date'][0]
            row = date_2.filter(pl.col('date') == t_date)
            if len(row) > 0:
                r = row.row(0, named=True)
                print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['adtm']:<20.6f}")

    print("=" * 100)
else:
    print("错误: 没有找到任何数据文件!")
