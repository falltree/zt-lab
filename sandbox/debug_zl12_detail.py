
"""详细调试 zl12 的问题"""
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
df = load_single_stock(symbol)
target_date = date(2025, 1, 2)

# 找到目标日期的位置
target_idx = df.filter(pl.col('date') <= target_date).height - 1
print(f"目标日期索引: {target_idx}")
print(f"目标日期: {df['date'][target_idx]}")

# 我们自己直接计算 dt，看看每一步的情况
from engines.factors_46 import _zlcc_dt, _sum_tdx

high_arr = df['high'].to_numpy()
low_arr = df['low'].to_numpy()
close_arr = df['close'].to_numpy()
open_arr = df['open'].to_numpy()
amount_arr = df['amount'].to_numpy()

# 计算 DT
dt = _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr)

print(f"\n目标日期的 DT 值: {dt[target_idx]:.2f}")
print(f"\n过去 30 天的 DT 值:")
for i in range(max(0, target_idx - 30), target_idx + 1):
    print(f"  {df['date'][i]}: {dt[i]:.2f}")

# 计算 zl12（250天总和）
print(f"\n计算 250 天总和...")
sum_manual = 0.0
for j in range(250):
    idx = target_idx - j
    if idx >= 0:
        sum_manual += dt[idx]

print(f"手动计算的 250 天总和: {sum_manual:.2f}")
print(f"函数计算的 zl12: {_sum_tdx(dt, 250)[target_idx]:.2f}")
print(f"用户说的正确值: 191250.0")
print(f"比例: {191250.0 / sum_manual:.3f}")

# 看看原始数据的 amount 值
print(f"\n原始数据:")
for i in range(max(0, target_idx - 10), target_idx + 1):
    print(f"  {df['date'][i]}: high={high_arr[i]}, low={low_arr[i]}, close={close_arr[i]}, amount={amount_arr[i]}")
