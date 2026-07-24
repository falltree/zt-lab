
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from core.state_manager import StateManager

print('=== 当前 factor_daily ===')
df_current = pl.read_parquet(PathGuard.get_factor_path('daily') / 'year=2026' / 'month=05' / 'data.parquet')

max_date = df_current.select(pl.col('date').max())
print('max_date:', max_date)

for sym in ['000603','000963']:
    print(f'\n{sym}:')
    print(df_current.filter(pl.col('symbol') == sym).select(['date']).tail(10))

print('\n设置 State 到 2026-05-20')
StateManager.load()
StateManager.set_last_update('factor_daily', '2026-05-20')
StateManager.save()
