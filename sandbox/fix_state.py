#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修正系统状态，确保状态与实际数据一致
"""
import sys
from pathlib import Path
from datetime import datetime, date

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.state_manager import StateManager
from core.logger import Logger

logger = Logger.get_logger("fix_state", "sandbox")


def main():
    logger.info("=" * 80)
    logger.info("修正系统状态")
    logger.info("=" * 80)
    
    StateManager.load()
    
    logger.info("\n当前状态:")
    for key in ["raw_daily", "raw_min60", "factor_daily", "factor_min60", "cs_daily", "cs_min60", "datahub"]:
        last_update = StateManager.get_last_update(key)
        logger.info(f"  {key:15s}: {last_update or 'Never'}")
    
    # 根据实际数据修正状态
    # 实际raw数据的最新日期是2026-05-11
    logger.info("\n修正raw_min60状态...")
    StateManager.set_last_update("raw_min60", "2026-05-11")
    
    # 修正factor和cs状态，让它们与raw数据同步
    logger.info("\n修正factor状态...")
    StateManager.set_last_update("factor_daily", "2026-05-11")
    StateManager.set_last_update("factor_min60", "2026-05-11")
    
    logger.info("\n修正cs状态...")
    StateManager.set_last_update("cs_daily", "2026-05-11")
    StateManager.set_last_update("cs_min60", "2026-05-11")
    
    # 保存状态
    StateManager.save()
    
    logger.info("\n修正后状态:")
    for key in ["raw_daily", "raw_min60", "factor_daily", "factor_min60", "cs_daily", "cs_min60", "datahub"]:
        last_update = StateManager.get_last_update(key)
        logger.info(f"  {key:15s}: {last_update or 'Never'}")
    
    logger.info("\n" + "=" * 80)
    logger.info("状态修正完成")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
