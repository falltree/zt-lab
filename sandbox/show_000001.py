
"""显示000001完整的46个因子数值"""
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

# 46个因子的完整列表
FACTOR_NAMES = [
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "mb", "ub", "lb", "bb", "band_width",
    "ma5", "ma10", "ma20", "ma30", "ma60", "ma135",
    "vol", "mavol5", "mavol35",
    "dif", "dea", "macd",
    "mtm", "mtmma",
    "cci",
    "pdi", "mdi", "adx",
    "br", "ar",
    "cr",
    "vr",
    "psy",
    "adtm",
    "k", "d", "j",
    "rsi1", "rsi2", "rsi3"
]

symbol = '000001'
target_date = date(2025, 1, 2)
df = load_single_stock(symbol)

from engines.factors_46 import compute_all_factors
df_factors = compute_all_factors(df)

df_target = df_factors.filter(pl.col('date') == target_date)

if len(df_target) > 0:
    row = df_target.to_dict(as_series=False)
    
    print(f"{'='*80}")
    print(f"深圳股票 000001（平安银行） - {target_date}")
    print(f"{'='*80}")
    
    print(f"\n基础数据:")
    print(f"  open:   {row['open'][0]:.2f}")
    print(f"  high:   {row['high'][0]:.2f}")
    print(f"  low:    {row['low'][0]:.2f}")
    print(f"  close:  {row['close'][0]:.2f}")
    print(f"  volume: {row['volume'][0]:.0f}")
    print(f"  amount: {row['amount'][0]:.0f}")
    
    print(f"\n{'='*80}")
    print(f"完整的46个因子数值:")
    print(f"{'='*80}")
    
    for factor in FACTOR_NAMES:
        if factor in row:
            val = row[factor][0]
            if isinstance(val, float):
                print(f"  {factor:12s}:  {val:10.2f}")
            else:
                print(f"  {factor:12s}:  {val}")
        else:
            print(f"  {factor:12s}:  [缺失]")
else:
    print(f"未找到 {target_date} 的数据！")
