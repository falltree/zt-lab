#!/usr/bin/env python3
"""Test single month factor calculation"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.logger import Logger
logger = Logger.get_logger('test_single', 'datahub')

logger.info("=" * 80)
logger.info("Testing single month factor calculation")
logger.info("=" * 80)

# Load a single month
import polars as pl
from core.path_guard import PathGuard
input_path = PathGuard.get_raw_path('min60', 2026, 5)
df_month = pl.read_parquet(input_path / 'data.parquet')
logger.info(f"Loaded {len(df_month)} records")
logger.info(f"Columns: {df_month.columns}")

# Calculate factors
from engines.factor.factor_engine import FactorEngine
df_factor = FactorEngine.calculate_factors(df_month)
logger.info(f"Calculated factors, {len(df_factor)} records")
logger.info(f"Factor columns: {[c for c in df_factor.columns if c not in ['datetime', 'symbol', 'open', 'high', 'low', 'close', 'volume']]}")

# Save
output_path = PathGuard.get_factor_path('min60', 2026, 5)
logger.info(f"Saving to: {output_path}")
PathGuard.ensure_dir(output_path)
df_factor.write_parquet(output_path / 'data.parquet')
logger.info("Saved!")

logger.info("=" * 80)
logger.info("Test complete!")
logger.info("=" * 80)
