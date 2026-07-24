#!/usr/bin/env python3
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import multiprocessing
from datetime import date
from core.logger import Logger
from trainer.registry.pipeline_registry import get_pipeline, PipelineRegistry
from core.path_guard import PathGuard

logger = Logger.get_logger("parallel_predict", "trainhub")

DATES = [
    date(2026, 5, 6),
    date(2026, 5, 7),
    date(2026, 5, 8),
    date(2026, 5, 11),
    date(2026, 5, 12),
    date(2026, 5, 13),
    date(2026, 5, 14),
    date(2026, 5, 15),
    date(2026, 5, 18),
    date(2026, 5, 19),
]

MAX_WORKERS = 2  # Limit to 2 workers to control memory usage

def process_single_date(target_date):
    try:
        logger.info(f"Starting prediction for {target_date}")
        PipelineRegistry.auto_discover()
        pipeline = get_pipeline("predict_latest")
        if pipeline is None:
            logger.error(f"Could not get predict_latest pipeline")
            return False

        success = pipeline.run(target_date=target_date.isoformat())
        if success:
            logger.info(f"SUCCESS: Completed prediction for {target_date}")
        else:
            logger.error(f"FAILED: Could not complete prediction for {target_date}")
        return success
    except Exception as e:
        logger.error(f"ERROR processing {target_date}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    logger.info("=" * 80)
    logger.info("Starting parallel prediction generation")
    logger.info(f"Dates to process: {len(DATES)}")
    logger.info(f"Max workers: {MAX_WORKERS}")
    logger.info("=" * 80)

    results = []
    with multiprocessing.Pool(processes=MAX_WORKERS) as pool:
        results = pool.map(process_single_date, DATES)

    success_count = sum(1 for r in results if r)
    logger.info(f"Completed! {success_count}/{len(DATES)} dates processed successfully")

    return 0 if success_count == len(DATES) else 1

if __name__ == "__main__":
    sys.exit(main())
