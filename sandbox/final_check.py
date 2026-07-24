
"""最终验证我们的因子计算"""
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
target_date = date(2025, 1, 2)
df = load_single_stock(symbol)
target_idx = df.filter(pl.col('date') <= target_date).height - 1

print(f"验证我们的实现...")
from engines.factors_46 import compute_all_factors

df_factors = compute_all_factors(df)
df_target = df_factors.filter(pl.col('date') == target_date)

if len(df_target) > 0:
    row = df_target.to_dict(as_series=False)
    print(f"\n600000 在 {target_date} 的因子:")
    print(f"  close:  {row['close'][0]:.2f}")
    print(f"  adx:    {row['adx'][0]:.6f}")
    print(f"  zl12:   {row['zl12'][0]:.2f}")
    print(f"\n用户期望的数值:")
    print(f"  zl12:   191250")
    print(f"  adx:    46.87")
    print(f"\n我们的计算结果:")
    print(f"  adx:    {row['adx'][0]:.6f}")
    print(f"  zl12:   {row['zl12'][0]:.2f}")
