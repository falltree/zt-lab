
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard

raw_path = PathGuard.get_raw_path('daily')
df = pl.read_parquet(raw_path / 'year=2026' / 'month=05' / 'data.parquet', columns=['symbol', 'date'])
print('Unique dates in raw May:')
print(sorted(df['date'].unique()))

print('\n000603 dates in May:')
print(sorted(df.filter(pl.col('symbol') == '000603')['date'].unique()))
