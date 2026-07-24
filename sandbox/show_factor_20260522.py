
import polars as pl
from datetime import date

df = pl.read_parquet('sandbox/full_factor_000603_000963.parquet')

print('=== 2026-05-22 000603 因子 ===')
row = df.filter((pl.col('symbol') == '000603') & (pl.col('date') == date(2026,5,22)))
print(row)

print('\n=== 2026-05-22 000963 因子 ===')
row = df.filter((pl.col('symbol') == '000963') & (pl.col('date') == date(2026,5,22)))
print(row)
