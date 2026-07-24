#!/usr/bin/env python3
"""Deduplicate all min60 raw data"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger('dedupe_all', 'datahub')

logger.info("=" * 80)
logger.info("Deduplicating ALL min60 raw data")
logger.info("=" * 80)

# Find all raw min60 files
raw_base = PathGuard.get_raw_path('min60', 2020, 1)
raw_root = Path(raw_base).parent.parent
logger.info(f"Raw data root: {raw_root}")

# Find all year=YYYY/month=MM directories
count_files = 0
count_records_removed = 0
for year_dir in sorted(raw_root.glob("year=*")):
    for month_dir in sorted(year_dir.glob("month=*")):
        data_file = month_dir / "data.parquet"
        if data_file.exists():
            logger.info(f"\nProcessing {data_file}")
            try:
                df = pl.read_parquet(data_file)
                original_count = len(df)
                df_unique = df.unique(subset=['symbol', 'datetime'])
                unique_count = len(df_unique)
                removed = original_count - unique_count
                if removed > 0:
                    logger.info(f"  {original_count} -> {unique_count} (-{removed} duplicates)")
                    df_unique.write_parquet(data_file)
                    count_records_removed += removed
                else:
                    logger.info(f"  No duplicates found ({unique_count})")
                count_files += 1
            except Exception as e:
                logger.error(f"  Error processing {data_file}: {e}")

logger.info("=" * 80)
logger.info(f"Done! Processed {count_files} files, removed {count_records_removed} duplicates in total")
logger.info("=" * 80)
