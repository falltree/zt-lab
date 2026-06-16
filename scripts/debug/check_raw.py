
import sys
sys.path.insert(0, '.')
import polars as pl
import glob

print("="*80)
print("📊 加载 300595 的完整原始数据")
print("="*80)

raw_files = sorted(glob.glob("storage/raw/min60/year=*/month=*/data.parquet"))
all_data = []

for f in raw_files:
    df_raw = pl.read_parquet(f)
    df_target = df_raw.filter(pl.col('stock_code') == "300595")
    if len(df_target) >0:
        all_data.append(df_target)

df_raw_all = pl.concat(all_data)
df_raw_all = df_raw_all.sort('datetime')

print(f"  总记录：{len(df_raw_all)}")
print(f"  日期范围：{df_raw_all['datetime'].min()} ~ {df_raw_all['datetime'].max()}")

print("\n  2026-04的前50条数据：")
df_april = df_raw_all.filter(pl.col('datetime').dt.year() == 2026)
df_april = df_april.filter(pl.col('datetime').dt.month() ==4)
print(df_april.select(['datetime','open','high','low','close','volume','amount']).head(50))
