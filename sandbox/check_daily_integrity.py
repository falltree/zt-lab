#!/usr/bin/env python3
"""Check daily data integrity"""
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger('check_daily', 'datahub')

logger.info("=" * 80)
logger.info("Checking Daily Data Integrity")
logger.info("=" * 80)

# Check RAW data
logger.info("\n[1/3] Checking RAW data...")
raw_base = PathGuard.get_raw_path('daily', 2014, 1)
raw_root = Path(raw_base).parent.parent

raw_partitions = defaultdict(dict)
for year_dir in sorted(raw_root.glob("year=*")):
    year = int(year_dir.name.split('=')[1])
    for month_dir in sorted(year_dir.glob("month=*")):
        month = int(month_dir.name.split('=')[1])
        data_file = month_dir / "data.parquet"
        if data_file.exists():
            df = pl.read_parquet(data_file)
            raw_partitions[year][month] = len(df)

logger.info(f"RAW: {len(raw_partitions)} years, {sum(len(m) for m in raw_partitions.values())} months total")
for year in sorted(raw_partitions.keys()):
    months = sorted(raw_partitions[year].keys())
    logger.info(f"  {year}: {len(months)} months - {months}")

# Check Factors data
logger.info("\n[2/3] Checking Factors data...")
factor_base = PathGuard.get_factor_path('daily', 2014, 1)
factor_root = Path(factor_base).parent.parent

factor_partitions = defaultdict(dict)
for year_dir in sorted(factor_root.glob("year=*")):
    year = int(year_dir.name.split('=')[1])
    for month_dir in sorted(year_dir.glob("month=*")):
        month = int(month_dir.name.split('=')[1])
        data_file = month_dir / "data.parquet"
        if data_file.exists():
            df = pl.read_parquet(data_file)
            factor_cols = [c for c in df.columns if c not in ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'year', 'month']]
            factor_partitions[year][month] = {'records': len(df), 'factors': len(factor_cols)}

logger.info(f"Factors: {len(factor_partitions)} years, {sum(len(m) for m in factor_partitions.values())} months total")
for year in sorted(factor_partitions.keys()):
    months = sorted(factor_partitions[year].keys())
    logger.info(f"  {year}: {len(months)} months - {months}")

# Check CS data
logger.info("\n[3/3] Checking CS data...")
cs_base = PathGuard.get_cs_path('daily', 2014, 1)
cs_root = Path(cs_base).parent.parent

cs_partitions = defaultdict(dict)
for year_dir in sorted(cs_root.glob("year=*")):
    year = int(year_dir.name.split('=')[1])
    for month_dir in sorted(year_dir.glob("month=*")):
        month = int(month_dir.name.split('=')[1])
        data_file = month_dir / "data.parquet"
        if data_file.exists():
            df = pl.read_parquet(data_file)
            cs_partitions[year][month] = len(df)

logger.info(f"CS: {len(cs_partitions)} years, {sum(len(m) for m in cs_partitions.values())} months total")
for year in sorted(cs_partitions.keys()):
    months = sorted(cs_partitions[year].keys())
    logger.info(f"  {year}: {len(months)} months - {months}")

# Summary
logger.info("\n" + "=" * 80)
logger.info("SUMMARY")
logger.info("=" * 80)

all_years = sorted(set(list(raw_partitions.keys()) + list(factor_partitions.keys()) + list(cs_partitions.keys())))
for year in all_years:
    raw_months = set(raw_partitions.get(year, {}).keys())
    factor_months = set(factor_partitions.get(year, {}).keys())
    cs_months = set(cs_partitions.get(year, {}).keys())

    missing_factors = raw_months - factor_months
    missing_cs = raw_months - cs_months

    if missing_factors or missing_cs:
        logger.warning(f"{year}: RAW={len(raw_months)} months, Factors={len(factor_months)} months, CS={len(cs_months)} months")
        if missing_factors:
            logger.error(f"  Missing factors: {sorted(missing_factors)}")
        if missing_cs:
            logger.error(f"  Missing CS: {sorted(missing_cs)}")
    else:
        logger.info(f"{year}: ✅ Complete ({len(raw_months)} months)")

total_raw_months = sum(len(m) for m in raw_partitions.values())
total_factor_months = sum(len(m) for m in factor_partitions.values())
total_cs_months = sum(len(m) for m in cs_partitions.values())

logger.info(f"\nTotal: RAW={total_raw_months}, Factors={total_factor_months}, CS={total_cs_months}")
