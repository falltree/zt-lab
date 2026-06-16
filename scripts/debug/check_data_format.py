"""
检查数据格式的脚本
"""

import sys
import pandas as pd
import polars as pl
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config
from engines.stock_filter import StockFilter

config = load_config()

# 1. 检查CS数据
print("=" * 80)
print("Checking CS data...")
print("=" * 80)
cs_dir = Path('storage/cs/daily')
cs_files = sorted(cs_dir.glob('**/data.parquet'), key=lambda p: p.stat().st_mtime, reverse=True)
if cs_files:
    df = pl.read_parquet(cs_files[0])
    print(f"CS data shape: {df.shape}")
    print(f"Columns: {df.columns[:20]}")
    print()
    
    # 检查前几行
    df_sample = df.head(5).to_pandas()
    print("Sample CS data:")
    print(df_sample[['date', 'stock_code', 'symbol_index']].to_string() if 'stock_code' in df_sample.columns else df_sample.to_string())
    print()

# 2. 检查股票过滤数据
print("=" * 80)
print("Checking stock filter data...")
print("=" * 80)
filter = StockFilter(config)
filter.load_stock_info()
print(f"Total stocks: {len(filter.stock_info_cache)}")
print()

# 打印前20个股票代码
items = list(filter.stock_info_cache.items())[:20]
print("Sample stock codes from filter:")
for code, info in items:
    print(f"  {code}: {info.get('stock_name', 'n/a')}, ST: {info.get('is_st', 'n/a')}, BJ: {info.get('is_bj', 'n/a')}")
print()

# 3. 尝试找到匹配
print("=" * 80)
print("Trying to find matching...")
print("=" * 80)
if 'stock_code' in df.columns:
    sample_codes = df['stock_code'].head(20).to_list()
    print(f"Sample stock codes from CS: {sample_codes}")
    print()
    
    found = 0
    for code in sample_codes:
        if code in filter.stock_info_cache:
            found += 1
            info = filter.stock_info_cache[code]
            print(f"  ✓ {code}: {info}")
        else:
            print(f"  ✗ {code}: not found")
    
    print()
    print(f"Found {found}/{len(sample_codes)} matching codes")
