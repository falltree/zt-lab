import sys
import os
sys.path.insert(0, os.getcwd())
import pandas as pd
import polars as pl
import time
from engines.symbol_map_manager import SymbolMapManager
from engines.factors_46 import compute_all_factors
config = __import__('utils.config', fromlist=['load_config']).load_config()
symbol_manager = SymbolMapManager(config)
# 只测试100只股票！这样快！
print("=== Testing with 100 stocks only ===")
df = pl.read_parquet("storage/raw/min60/year=2022/month=01/data.parquet")
# 获取所有股票代码
stocks = list(df['stock_code'].unique())[:100]
print(f"Selecting {len(stocks)} test stocks")
df = df.filter(pl.col('stock_code').is_in(stocks))
print(f"Test data size: {len(df)}")
# 加symbol index
stock_codes = df['stock_code'].to_list()
symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
df = df.with_columns(pl.Series("symbol_index", symbol_indices).cast(pl.Int32))
df = df.sort(['symbol_index', 'date'])
test_df = df.select(['symbol_index', 'date', 'datetime', 'open', 'high', 'low', 'close', 'volume', 'amount'])
# 计算因子
t0 = time.time()
factor_df = compute_all_factors(test_df, 'min60')
t1 = time.time()
print(f"\n=== Complete! ===")
print(f"Time: {t1 - t0:.2f} seconds")
print(f"Records: {len(factor_df)}")
print(f"Columns: {len(factor_df.columns)}")
print(f"\nSample factors (first 3 rows):")
sample = factor_df.head(3).to_pandas()
cols = [c for c in sample.columns if not c.endswith('_rank') and not c.endswith('_std')][:15]
print(sample[cols])
print("\n✅ Test successful!")
