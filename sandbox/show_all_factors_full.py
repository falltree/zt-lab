
import polars as pl
from datetime import date

df = pl.read_parquet('sandbox/full_factor_000603_000963.parquet')
pl.Config.set_tbl_cols(-1)  # 显示所有列

print_factors = [
    'symbol', 'date',
    'pdi', 'mdi', 'adx',
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
    'rsi1', 'rsi2', 'rsi3',
    'k', 'd', 'j',
    'cci', 'adtm',
    'vol', 'mavol5', 'mavol35',
    'ub', 'lb', 'mb', 'band_width', 'bb',
    'dif', 'dea', 'macd'
]

print('=== 2026-05-22 000603 完整因子 ===')
row = df.filter((pl.col('symbol') == '000603') & (pl.col('date') == date(2026,5,22)))
print(row.select(print_factors).transpose(include_header=True))

print('\n=== 2026-05-22 000963 完整因子 ===')
row = df.filter((pl.col('symbol') == '000963') & (pl.col('date') == date(2026,5,22)))
print(row.select(print_factors).transpose(include_header=True))
