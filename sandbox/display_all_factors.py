
"""完整列出两只股票的46个因子数据"""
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

from engines.factors_46 import compute_all_factors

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

def display_factors(symbol, target_date, title):
    df = load_single_stock(symbol)
    df_factors = compute_all_factors(df)
    df_target = df_factors.filter(pl.col('date') == target_date)
    
    print(f"\n{'='*80}")
    print(f"{title}")
    print(f"股票: {symbol}")
    print(f"日期: {target_date}")
    print(f"{'='*80}")
    
    if len(df_target) == 0:
        print(f"无数据")
        return
    
    row = df_target.to_dict(as_series=False)
    
    # 显示基础数据
    print(f"\n基础数据:")
    print(f"  open:  {row['open'][0]:.4f}")
    print(f"  high:  {row['high'][0]:.4f}")
    print(f"  low:   {row['low'][0]:.4f}")
    print(f"  close: {row['close'][0]:.4f}")
    print(f"  vol:   {row['volume'][0]:.0f}")
    print(f"  amount:{row['amount'][0]:.0f}")
    
    # 显示完整46个因子
    print(f"\n{'='*80}")
    print(f"完整46个因子数据:")
    print(f"{'='*80}")
    for i, factor in enumerate(FACTOR_NAMES, 1):
        if factor in row:
            val = row[factor][0]
            if isinstance(val, float):
                print(f"{i:2d}. {factor:12s} = {val:12.6f}")
            else:
                print(f"{i:2d}. {factor:12s} = {val}")
        else:
            print(f"{i:2d}. {factor:12s} = [缺失]")

# 显示两只股票的数据
display_factors('600000', date(2025, 1, 2), "上海股票 - 600000 浦发银行")
display_factors('000001', date(2025, 1, 2), "深圳股票 - 000001 平安银行")
display_factors('600000', date(2026, 1, 5), "上海股票 - 600000 浦发银行")
display_factors('000001', date(2026, 1, 5), "深圳股票 - 000001 平安银行")
