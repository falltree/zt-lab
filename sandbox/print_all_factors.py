
import polars as pl
from datetime import date

df = pl.read_parquet('sandbox/full_factor_000603_000963.parquet')

factor_list = [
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

for sym in ['000603', '000963']:
    print(f"\n{'='*60}")
    print(f"=== {sym} | 2026-05-22 ===")
    print(f"{'='*60}")
    
    row = df.filter((pl.col('symbol') == sym) & (pl.col('date') == date(2026,5,22)))
    d = row.row(0, named=True)
    
    for col in factor_list:
        val = d[col]
        print(f"{col:12} : {val}")
