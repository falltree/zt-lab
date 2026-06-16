
import polars as pl
import os
from utils.config import load_config

config = load_config()
raw_path = os.path.join(config['storage']['raw_path'], 'min60')

print("="*80)
print("检查min60各月份数据大小")
print("="*80)

total_records = 0
all_months = []

import glob
for f in sorted(glob.glob(f"{raw_path}/year=*/month=*/data.parquet")):
    df = pl.read_parquet(f)
    parts = f.split('/')
    year = int(parts[-3].replace('year=', ''))
    month = int(parts[-2].replace('month=', ''))
    print(f"{year}-{month:02d}: {len(df):,} records")
    all_months.append((year, month, len(df)))
    total_records += len(df)

print(f"\nTotal: {total_records:,} records")

print("\n" + "="*80)
print("数据量排序（从大到小）")
print("="*80)
sorted_months = sorted(all_months, key=lambda x: -x[2])
for y, m, cnt in sorted_months[:10]:
    print(f"{y}-{m:02d}: {cnt:,} records")
