
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from core.state_manager import StateManager
from core.logger import Logger
from engines.incremental.update_engine import IncrementalUpdater
from engines.factors.factor_engine import FactorEngine

logger = Logger.get_logger('test_incremental_factor', 'datahub')

StateManager.load()
print('准备运行 incremental factor update 只到 2026-05-22')
result = IncrementalUpdater.update('daily', workers=5)
print('Result:', result)

# 现在读取结果看看
print('\n现在读取更新后的 000603 和 000963')
df_update = pl.read_parquet(PathGuard.get_factor_path('daily') / 'year=2026' / 'month=05' / 'data.parquet')
print(df_update.select(['date']).max())
for sym in ['000603', '000963']:
    print(f'\n{sym}')
    print(df_update.filter(pl.col('symbol') == sym).tail(10).select(['date', 'pdi', 'mdi', 'adx']))
