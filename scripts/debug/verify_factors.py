
import polars as pl
import os
from utils.config import load_config
from engines.symbol_map_manager import SymbolMapManager

config = load_config()
symbol_manager = SymbolMapManager(config)

factors_path = os.path.join(config['storage']['factors_path'], 'min60')

print("="*80)
print("验证min60因子数据")
print("="*80)

import glob
files = sorted(glob.glob(f"{factors_path}/year=*/month=*/data.parquet"))
print(f"Found {len(files)} month files")

print("\nChecking a sample month (2023-09)...")
sample_file = os.path.join(factors_path, "year=2023", "month=09", "data.parquet")
df = pl.read_parquet(sample_file)
print(f"Sample file records: {len(df):,}")
print(f"Columns: {list(df.columns)}")

print(f"\nChecking a sample stock (000001)...")
if 'stock_code' in df.columns:
    sample_stock = df.filter(pl.col('stock_code') == '000001').sort('datetime')
else:
    sample_stock = df.filter(pl.col('symbol_index') == symbol_manager.get_index('000001')).sort('datetime')
print(f"Stock 000001 has {len(sample_stock)} records")
print(sample_stock[['datetime', 'open', 'high', 'low', 'close', 'volume', 'ma5', 'ma10', 'ma20', 'rsi', 'macd']].head(10))

print("\n" + "="*80)
print("Checking MA values make sense...")
print("="*80)
valid_count = 0
invalid_count = 0
for idx, row in enumerate(sample_stock.to_dicts()):
    if idx < 20:
        continue
    close = row['close']
    ma5 = row['ma5']
    ma10 = row['ma10']
    ma20 = row['ma20']
    if ma5 is None or ma10 is None or ma20 is None:
        continue
    if abs(close - ma5) > close * 0.2 or abs(close - ma10) > close * 0.3 or abs(close - ma20) > close * 0.4:
        print(f"Warning: Possible invalid values at {row['datetime']}: close={close}, ma5={ma5}, ma10={ma10}, ma20={ma20}")
        invalid_count += 1
    else:
        valid_count += 1

print(f"\nValid: {valid_count}, Invalid: {invalid_count}")

if invalid_count == 0 and valid_count > 0:
    print("\n✅ Existing factor data looks correct!")
else:
    print("\n⚠️ Existing factor data might have issues!")
