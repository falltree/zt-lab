
"""验证修复后的因子计算"""
import sys
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl
import numpy as np

print("加载单个股票数据...")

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

symbol = '000001'
target_date = date(2025, 1, 2)
df = load_single_stock(symbol)

print(f"加载了 {len(df)} 条数据")
print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")

from engines.factors_46 import compute_all_factors

print("\n开始计算所有因子...")
df_factors = compute_all_factors(df)

print(f"\n计算完成，因子数据行数: {len(df_factors)}")

df_target = df_factors.filter(pl.col('date') == target_date)

if len(df_target) > 0:
    row = df_target.to_dict(as_series=False)
    print(f"\n{symbol} 在 {target_date} 的因子值:")
    
    # 46个因子的完整列表
    factor_list = [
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
    
    print(f"\n{'='*80}")
    print("完整46个因子:")
    print(f"{'='*80}")
    for i, factor in enumerate(factor_list, 1):
        if factor in row:
            val = row[factor][0]
            if isinstance(val, float):
                print(f"{i:2d}. {factor:12s}: {val:12.4f}")
            else:
                print(f"{i:2d}. {factor:12s}: {val}")
        else:
            print(f"{i:2d}. {factor:12s}: [缺失]")
else:
    print(f"\n未找到 {target_date} 的数据")
    # 查找最近的日期
    print(f"\n最近的可用日期:")
    df_recent = df_factors.sort('date', descending=True).head(5)
    for d in df_recent['date']:
        print(f"  {d}")
