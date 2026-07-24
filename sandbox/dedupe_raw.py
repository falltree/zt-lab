#!/usr/bin/env python3
"""Deduplicate raw min60 data"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger('dedupe', 'datahub')

logger.info("=" * 80)
logger.info("Deduplicating 2026-05 min60 data")
logger.info("=" * 80)

# Load
input_path = PathGuard.get_raw_path('min60', 2026, 5)
df = pl.read_parquet(input_path / 'data.parquet')
logger.info(f"Loaded {len(df)} records")

# Check duplicates
df_unique = df.unique(subset=['symbol', 'datetime'])
logger.info(f"Unique records: {len(df_unique)}")
logger.info(f"Removed {len(df) - len(df_unique)} duplicates")

# Save back
df_unique.write_parquet(input_path / 'data.parquet')
logger.info("Saved deduplicated data")

# Verify
df_check = pl.read_parquet(input_path / 'data.parquet')
logger.info(f"Verified: {len(df_check)} unique records")
logger.info(f"Sample:\n{df_check.head(10)}")
