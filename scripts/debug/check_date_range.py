import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
from engines.symbol_map_manager import SymbolMapManager

def check_date_range():
    config = load_config()
    raw_engine = RawEngine(config)
    
    raw_data = raw_engine.load_all_stocks(restore_symbols=False)
    if not raw_data:
        print("No data found")
        return
    
    first_stock = list(raw_data.keys())[0]
    df = raw_data[first_stock]
    df['date'] = pd.to_datetime(df['date'])
    
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    print(f"总交易日数: {len(df)}")
    print(f"\n最近10个交易日:")
    print(df['date'].sort_values(ascending=False).head(10).to_string())
    
    # 选择最后一个有完整因子数据的日期
    from engines.factors_46 import compute_all_factors
    import polars as pl
    df['stock_code'] = 'TEST'
    df_polars = pl.from_pandas(df)
    df_factors = compute_all_factors(df_polars).to_pandas()
    
    # 找非NaN最多的日期
    non_nan_counts = {}
    for date in df_factors['date'].unique():
        date_data = df_factors[df_factors['date'] == date]
        from engines.factors_46 import FACTOR_LIST
        valid_count = 0
        for factor in FACTOR_LIST:
            if factor in date_data.columns and not pd.isna(date_data[factor].iloc[0]):
                valid_count += 1
        non_nan_counts[date] = valid_count
    
    best_date = max(non_nan_counts, key=lambda k: non_nan_counts[k])
    print(f"\n因子数据最完整的日期: {best_date.date()} ({non_nan_counts[best_date]}个因子)")
    
    # 查看最近几个交易日
    print(f"\n最近几个交易日的因子完整性:")
    recent_dates = df_factors['date'].sort_values(ascending=False).head(20)
    for date in recent_dates:
        cnt = non_nan_counts.get(date, 0)
        print(f"  {date.date()}: {cnt}个因子")
    
    return best_date

check_date_range()