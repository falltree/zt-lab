#!/usr/bin/env python3
"""Compute ALL factors and CS for min60 data"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from core.logger import Logger
from engines.factors_46 import compute_all_factors

logger = Logger.get_logger('compute_all', 'datahub')

logger.info("=" * 80)
logger.info("Compute ALL min60 factors + CS")
logger.info("=" * 80)

# Find all raw min60 files
raw_base = PathGuard.get_raw_path('min60', 2020, 1)
raw_root = Path(raw_base).parent.parent
logger.info(f"Raw data root: {raw_root}")

# Step 1: Compute Factors for all months
months = []
for year_dir in sorted(raw_root.glob("year=*")):
    year = int(year_dir.name.split('=')[1])
    for month_dir in sorted(year_dir.glob("month=*")):
        month = int(month_dir.name.split('=')[1])
        data_file = month_dir / "data.parquet"
        if data_file.exists():
            months.append((year, month))

logger.info(f"Found {len(months)} months to process")

# Process each month
processed_count = 0
total_records = 0
for year, month in months:
    logger.info(f"\n--- Processing {year}-{month:02d} ---")
    try:
        # Load raw
        raw_path = PathGuard.get_raw_path('min60', year, month)
        df_raw = pl.read_parquet(raw_path / "data.parquet")
        logger.info(f"  Raw: {len(df_raw)} records")
        
        # Compute factors
        df_factor = compute_all_factors(df_raw.sort(['symbol', 'datetime']))
        factor_cols = [c for c in df_factor.columns if c not in ['symbol', 'date', 'session', 'open', 'high', 'low', 'close', 'volume', 'amount', 'datetime']]
        logger.info(f"  Factors: {len(df_factor)} records, {len(factor_cols)} factors")
        
        # Save factors
        factor_path = PathGuard.get_factor_path('min60', year, month)
        PathGuard.ensure_dir(factor_path)
        df_factor.write_parquet(factor_path / "data.parquet")
        logger.info(f"  Saved to {factor_path}")
        
        # Compute CS
        time_col = 'datetime'
        # Keep only needed columns for CS
        df_cs = df_factor.select(
            ['symbol', time_col] + [c for c in df_factor.columns if c not in ['date', 'session', 'open', 'high', 'low', 'close', 'volume', 'amount', 'symbol', time_col]]
        )
        
        def cs_normalize(group):
            # Clip 1-99%
            q1 = group.quantile(0.01)
            q99 = group.quantile(0.99)
            clipped = group.clip(lower_bound=q1, upper_bound=q99)
            # Normalize
            mean_val = clipped.mean()
            std_val = clipped.std()
            normalized = (clipped - mean_val) / (std_val + 1e-6)
            return normalized
        
        # Apply cross-section normalization
        for col in df_cs.columns:
            if col not in ['symbol', time_col]:
                df_cs = df_cs.with_columns(
                    pl.col(col).over(time_col).map_batches(cs_normalize).alias(col)
                )
        
        # Save CS
        cs_path = PathGuard.get_cs_path('min60', year, month)
        PathGuard.ensure_dir(cs_path)
        df_cs.write_parquet(cs_path / "data.parquet")
        logger.info(f"  CS saved to {cs_path}")
        
        processed_count += 1
        total_records += len(df_raw)
        
    except Exception as e:
        logger.error(f"  Error processing {year}-{month:02d}: {e}")
        import traceback
        logger.error(traceback.format_exc())

logger.info("=" * 80)
logger.info(f"Done! Processed {processed_count}/{len(months)} months, total {total_records} records")
logger.info("=" * 80)
