#!/usr/bin/env python3
import sys
import json
from datetime import date
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from core.path_guard import PathGuard
from core.logger import Logger
from trainer.loader import load_cs
from trainer.registry.pipeline_registry import get_pipeline, PipelineRegistry
PipelineRegistry.auto_discover()

logger = Logger.get_logger("backfill_predictions", "trainhub")

def main():
    logger.info("=" * 80)
    logger.info("Prediction Backfill Checker")
    logger.info("=" * 80)

    # Step 1: Get available dates from CS
    logger.info("\n[1/4] Loading available dates from CS...")
    daily_cs = load_cs('daily', start_date='2026-05-01')
    if daily_cs is None:
        logger.error("Failed to load daily CS")
        return 1

    available_dates = sorted(daily_cs['date'].unique().to_list())
    logger.info(f"  Available trading days: {len(available_dates)}")
    for d in available_dates:
        logger.info(f"    {d}")

    # Step 2: Check existing snapshots and top20
    logger.info("\n[2/4] Checking existing files...")
    snapshot_dir = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
    top20_dir = PathGuard.get_project_root() / "storage" / "predictions" / "top20"

    existing_snapshots = set()
    existing_top20 = set()

    if snapshot_dir.exists():
        for f in snapshot_dir.glob("*.parquet"):
            if f.stem:
                try:
                    existing_snapshots.add(date.fromisoformat(f.stem))
                except:
                    pass

    if top20_dir.exists():
        for f in top20_dir.glob("*.parquet"):
            if f.stem:
                try:
                    existing_top20.add(date.fromisoformat(f.stem))
                except:
                    pass

    logger.info(f"  Existing snapshots: {len(existing_snapshots)}")
    logger.info(f"  Existing top20: {len(existing_top20)}")

    # Step 3: Identify missing dates
    logger.info("\n[3/4] Identifying missing dates...")
    missing_snapshots = []
    missing_top20 = []
    all_missing = []

    for d in available_dates:
        has_snap = d in existing_snapshots
        has_top = d in existing_top20

        if not has_snap or not has_top:
            all_missing.append(d)
            if not has_snap:
                missing_snapshots.append(d)
            if not has_top:
                missing_top20.append(d)

    logger.info(f"  Missing snapshots: {missing_snapshots}")
    logger.info(f"  Missing top20: {missing_top20}")
    logger.info(f"  Total dates to backfill: {len(all_missing)}")

    if len(all_missing) == 0:
        logger.info("  All dates are complete!")
        return 0

    # Step 4: Backfill missing dates
    logger.info("\n[4/4] Backfilling missing predictions...")
    predict_pipeline = get_pipeline("predict_latest")

    if predict_pipeline is None:
        logger.error("predict_latest pipeline not found")
        return 1

    for target_date in all_missing:
        logger.info(f"\n--- Backfilling {target_date} ---")
        try:
            success = predict_pipeline.run(target_date=target_date.isoformat())
            if success:
                logger.info(f"✓ {target_date} completed successfully")
            else:
                logger.error(f"✗ {target_date} failed")
        except Exception as e:
            logger.error(f"✗ {target_date} exception: {e}")
            import traceback
            traceback.print_exc()

    logger.info("\nBackfill process completed!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
