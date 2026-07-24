#!/usr/bin/env python3
"""Debug factor calculation"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger('debug', 'datahub')

logger.info("=" * 80)
logger.info("Debug: Step 1 - Load data")
logger.info("=" * 80)
input_path = PathGuard.get_raw_path('min60', 2026, 5)
df_month = pl.read_parquet(input_path / 'data.parquet')
logger.info(f"Loaded {len(df_month)} records")
logger.info(f"Columns: {list(df_month.columns)}")
logger.info(f"First 5 rows:\n{df_month.head(5)}")

logger.info("=" * 80)
logger.info("Debug: Step 2 - Test simple calculations")
logger.info("=" * 80)

# Sort by symbol and datetime
df_sorted = df_month.sort(['symbol', 'datetime'])
logger.info(f"Sorted: {len(df_sorted)} records")

# Test simple groupby and rolling
test_exprs = [
    pl.col('close').rolling_mean(5).over('symbol').alias('test_ma5')
]

df_test = df_sorted.with_columns(test_exprs)
logger.info(f"Test calculation done, test_ma5 stats:\n{df_test['test_ma5'].describe()}")
logger.info(f"First 5 test rows:\n{df_test[['symbol', 'datetime', 'close', 'test_ma5']].head(10)}")

logger.info("=" * 80)
logger.info("Debug: Step 3 - Call actual compute_all_factors")
logger.info("=" * 80)

from engines.factors_46 import compute_all_factors
try:
    df_factor = compute_all_factors(df_sorted)
    logger.info(f"compute_all_factors done! {len(df_factor)} records")
    logger.info(f"Columns: {list(df_factor.columns)}")
    
    # Save
    out_path = PathGuard.get_factor_path('min60', 2026, 5)
    PathGuard.ensure_dir(out_path)
    df_factor.write_parquet(out_path / 'data.parquet')
    logger.info(f"Saved to {out_path}")

    logger.info("=" * 80)
    logger.info("Debug: Factor count check")
    factor_cols = [c for c in df_factor.columns if c not in ['symbol', 'datetime', 'open', 'high', 'low', 'close', 'volume', 'amount', 'date', 'session']]
    logger.info(f"Factor count: {len(factor_cols)}")
    logger.info(f"Factor columns: {factor_cols}")

except Exception as e:
    logger.error(f"Error in compute_all_factors: {e}")
    import traceback
    logger.error(traceback.format_exc())
