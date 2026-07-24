#!/usr/bin/env python3
"""
验证KDJ因子 - 全新股票
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl
import numpy as np
from datetime import datetime
from core.tdx import tdx_llv, tdx_hhv, tdx_sma
from core.path_guard import PathGuard


def compute_kdj_single(high_arr, low_arr, close_arr, n=9, m1=3, m2=3):
    """计算单只股票的KDJ因子"""
    llt = tdx_llv(low_arr, n)
    hht = tdx_hhv(high_arr, n)
    len_arr = len(close_arr)
    rsv = np.zeros(len_arr)
    rsv[:] = np.nan
    for i in range(len_arr):
        llv_val = llt[i]
        hhv_val = hht[i]
        if np.isnan(llv_val) or np.isnan(hhv_val) or hhv_val == llv_val:
            continue
        rsv[i] = (close_arr[i] - llv_val) / (hhv_val - llv_val) * 100.0
    k = tdx_sma(rsv, m1, 1)
    d = tdx_sma(k, m2, 1)
    j = 3 * k - 2 * d
    return k, d, j


def compute_kdj(df):
    """计算KDJ因子 - 按symbol分组计算"""
    result = df.clone()
    
    # 初始化结果数组
    k_arr = np.zeros(len(df))
    k_arr[:] = np.nan
    d_arr = np.zeros(len(df))
    d_arr[:] = np.nan
    j_arr = np.zeros(len(df))
    j_arr[:] = np.nan
    
    # 按symbol分组计算
    symbols = df['symbol'].unique().to_list()
    
    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)
        
        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()
        close_arr = symbol_df['close'].to_numpy()
        
        k, d, j = compute_kdj_single(high_arr, low_arr, close_arr)
        
        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        k_arr[symbol_indices] = k
        d_arr[symbol_indices] = d
        j_arr[symbol_indices] = j
    
    return result.with_columns([
        pl.Series("k", k_arr),
        pl.Series("d", d_arr),
        pl.Series("j", j_arr),
    ])


print("=" * 140)
print(" " * 60 + "KDJ 因子验证（全新股票）")
print("=" * 140)
print()

# 读取数据
print("[1/4] 读取日线数据...")
data_files = []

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

dfs = []
for file in data_files:
    if os.path.exists(file):
        dfs.append(pl.read_parquet(file))

df = pl.concat(dfs)
df = df.sort(["symbol", "date"])
print(f"总数据行数: {len(df)}")
print()

# 选择全新股票（从未验证过的）
# 已验证过的股票：000001,000002,000004,000005,000007,000008,000063,600000,600001,600004,600006
print("[2/4] 选择全新股票...")
selected_symbols = ['000009', '600007']
print(f"选中全新股票: {selected_symbols}")
print("  - 000009 (深圳): 中国宝安")
print("  - 600007 (上海): 上海汽车")
print()

# 筛选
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

# 计算KDJ
print("[3/4] 计算KDJ...")
result = compute_kdj(df)
print("计算完成")
print()

# 显示结果
print("[4/4] 显示结果...")
print()
print("=" * 140)
header = "市场        股票代码     日期              k                    d                    j"
print(header)
print("-" * 140)

for symbol in selected_symbols:
    market = "深圳"
    if symbol.startswith('6'):
        market = "上海"
    
    # 2020年1月第一个交易日
    symbol_data = result.filter(pl.col('symbol') == symbol)
    date_2020 = symbol_data.filter((pl.col('date').dt.year() == 2020) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2020) > 0:
        t_date = date_2020['date'][0]
        row = date_2020.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['k']:<20.6f} {r['d']:<20.6f} {r['j']:<20.6f}")
    
    # 2021年1月第一个交易日
    date_2021 = symbol_data.filter((pl.col('date').dt.year() == 2021) & (pl.col('date').dt.month() == 1)).sort('date')
    if len(date_2021) > 0:
        t_date = date_2021['date'][0]
        row = date_2021.filter(pl.col('date') == t_date)
        if len(row) > 0:
            r = row.row(0, named=True)
            print(f"{market:<10} {r['symbol']:<12} {str(t_date):<15} {r['k']:<20.6f} {r['d']:<20.6f} {r['j']:<20.6f}")

print("=" * 140)
