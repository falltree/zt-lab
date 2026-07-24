#!/usr/bin/env python3
"""Test min60 factor and cs rebuild"""
import sys
from pathlib import Path

# Add the project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.logger import Logger
logger = Logger.get_logger('test_min60', 'datahub')

logger.info("=" * 80)
logger.info("Starting min60 factor test")
logger.info("=" * 80)

from engines.factor.factor_engine import FactorEngine
result = FactorEngine.rebuild_min60(force=True)
logger.info(f"Factor rebuild result: {result}")

logger.info("=" * 80)
logger.info("Starting min60 cs rebuild")
logger.info("=" * 80)

from engines.cs.cs_engine import CSEngine
cs_result = CSEngine.rebuild_min60(force=True)
logger.info(f"CS rebuild result: {cs_result}")

logger.info("=" * 80)
logger.info("Test complete!")
logger.info("=" * 80)
