import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
import time
from utils.config import load_config
from engines.factor_engine import FactorEngine
config = load_config()
factor_engine = FactorEngine(config)
# 先看看有什么文件
print("\n=== Check min60 files ===")
import glob
files = glob.glob("storage/raw/min60/*/*/data.parquet")
print(f"Found {len(files)} files")
# 先只测试1个月：2022-01
print("\n=== Test factor calculation for one month ===")
import polars as pl
df = pl.read_parquet("storage/raw/min60/year=2022/month=01/data.parquet")
print(f"Loaded {len(df)} records")
from engines.symbol_map_manager import SymbolMapManager
symbol_manager = SymbolMapManager(config)
# 加symbol_index并预处理
stock_codes = df['stock_code'].to_list()
symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
df = df.with_columns(pl.Series("symbol_index", symbol_indices).cast(pl.Int32))
# 按顺序排序
df = df.sort(['symbol_index', 'date'])
print(f"Preprocessed, ready to compute")
# 只保留需要的列
test_df = df.select(['symbol_index', 'date', 'datetime', 'open', 'high', 'low', 'close', 'volume', 'amount'])
# 计算所有因子
from engines.factors_46 import compute_all_factors
t0 = time.time()
factor_df = compute_all_factors(test_df, 'min60')
t1 = time.time()
print(f"\n=== Factor calculation complete ===")
print(f"Time: {t1 - t0:.2f} seconds")
print(f"Records: {len(factor_df)}")
print(f"\n=== Sample factor data (5 rows) ===")
sample = factor_df.head(5).to_pandas()
cols = [c for c in sample.columns if not c.endswith('_rank') and not c.endswith('_std')][:15]
print(sample[cols])
print("\n✅ Test complete!")
