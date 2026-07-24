#!/usr/bin/env python3
"""
直接运行 rebuild_daily，一劳永逸！
"""
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')

from engines.factors.factor_engine import FactorEngine
from core.logger import Logger

# 设置日志
logger = Logger.get_logger("run_rebuild", "datahub")

if __name__ == "__main__":
    logger.info("=" * 80)
    logger.info("直接运行 rebuild_daily")
    logger.info("=" * 80)
    
    success = FactorEngine.rebuild_daily(force=True)
    
    if success:
        logger.info("=" * 80)
        logger.info("rebuild_daily 成功！")
        logger.info("=" * 80)
    else:
        logger.error("rebuild_daily 失败！")
        sys.exit(1)
