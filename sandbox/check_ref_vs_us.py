
"""直接用用户给的参考逻辑来对比验证"""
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

# 加载数据
symbol = '600000'
df = load_single_stock(symbol)
target_date = date(2025, 1, 2)

print("数据列:", df.columns)
print("\n目标日期前5条数据:")
print(df.filter(pl.col('date') <= target_date).tail(10))

# 检查 volume 和 amount 的关系
print("\n检查 volume 和 amount:")
tmp = df.filter(pl.col('date') <= target_date).tail(1)
print(tmp[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']])

# 测试：用 amount，或者用 volume * close，看看是什么结果
tmp_row = tmp.to_dicts()[0]
close = tmp_row['close']
volume = tmp_row['volume']
amount = tmp_row['amount']

print(f"\n计算检查:")
print(f"  close × volume = {close * volume}")
print(f"  amount = {amount}")
print(f"  ratio = {amount / (close * volume):.4f}")
