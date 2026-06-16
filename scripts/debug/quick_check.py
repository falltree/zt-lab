
import polars as pl
from pathlib import Path

config = {
    'storage': {
        'raw_path': 'storage/raw',
        'factors_path': 'storage/factors',
        'cs_path': 'storage/cs'
    }
}

factors_path = Path(config['storage']['factors_path']) / 'min60'

print("="*80)
print("Quick check of min60 factors data")
print("="*80)

# 1. 检查文件存在性
months = []
for year_dir in sorted(factors_path.glob("year=*")):
    for month_dir in sorted(year_dir.glob("month=*")):
        parquet_file = month_dir / 'data.parquet'
        if parquet_file.exists():
            year = int(year_dir.name.replace("year=", ""))
            month = int(month_dir.name.replace("month=", ""))
            months.append((year, month, parquet_file))

print(f"\nFound {len(months)} months of factor data")
print(f"Months: {[f'{y}-{m:02d}' for y, m, _ in months]}")

# 2. 检查最新一个月的数据
if months:
    latest_year, latest_month, latest_file = months[-1]
    print(f"\nChecking data from {latest_year}-{latest_month:02d}...")
    df = pl.read_parquet(latest_file)
    print(f"  Total records: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    
    # 检查单个股票
    print(f"\nChecking single stock (000001)...")
    stock_000001 = df.filter(pl.col('stock_code') == '000001').sort('datetime')
    print(f"  Records for 000001: {len(stock_000001)}")
    print(f"\nFirst 5 rows:")
    print(stock_000001[['datetime', 'open', 'close', 'ma5', 'ma10', 'ma20']].head())
    
    print(f"\nLast 5 rows:")
    print(stock_000001[['datetime', 'open', 'close', 'ma5', 'ma10', 'ma20']].tail())
    
    # 检查因子值范围
    print(f"\nChecking factor value ranges:")
    factor_cols = ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'rsi', 'dif', 'dea', 'macd', 'mb', 'ub', 'lb', 'band_width', 'vol', 'mavol5']
    for col in factor_cols:
        if col in df.columns:
            non_null = df[col].not_null().sum()
            min_val = df[col].min()
            max_val = df[col].max()
            print(f"  {col:12s}: non-null={non_null:8d}/{len(df):8d}, min={min_val:12.4f}, max={max_val:12.4f}")

print("\n" + "="*80)
