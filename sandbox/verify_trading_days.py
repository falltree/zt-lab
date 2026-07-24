#!/usr/bin/env python3
"""
验证warmup窗口使用的是交易日，不是自然日
"""
import sys
import os
from pathlib import Path
from datetime import timedelta

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import date
from engines.incremental.update_engine import (
    get_max_factor_window,
    get_all_trading_days,
    get_all_affected_dates,
)
from core.logger import Logger

logger = Logger.get_logger("verify_trading_days", "datahub")


def main():
    logger.info("=" * 80)
    logger.info("验证warmup窗口使用的是交易日")
    logger.info("=" * 80)
    
    # 1. 获取所有交易日
    logger.info("\n1️⃣ 获取所有交易日")
    trading_days = get_all_trading_days("daily")
    logger.info(f"   总交易日数: {len(trading_days)}")
    logger.info(f"   开始日期: {trading_days[0]}")
    logger.info(f"   结束日期: {trading_days[-1]}")
    
    # 2. 模拟新增日期
    logger.info("\n2️⃣ 模拟新增日期")
    if len(trading_days) >= 300:
        new_dates = trading_days[-2:]
        logger.info(f"   新增日期: {new_dates}")
        
        # 3. 计算完整日期范围（新增+warmup）
        logger.info("\n3️⃣ 计算完整日期范围（新增+warmup）")
        all_affected_dates = get_all_affected_dates(new_dates, freq="daily")
        logger.info(f"   完整日期范围: {len(all_affected_dates)} 天")
        logger.info(f"   开始日期: {all_affected_dates[0]}")
        logger.info(f"   结束日期: {all_affected_dates[-1]}")
        
        # 4. 对比交易日和自然日
        logger.info("\n4️⃣ 对比交易日和自然日")
        start_date = all_affected_dates[0]
        end_date = all_affected_dates[-1]
        
        # 计算自然日天数
        natural_days = (end_date - start_date).days + 1
        logger.info(f"   自然日天数: {natural_days} 天 (从 {start_date} 到 {end_date})")
        logger.info(f"   交易日天数: {len(all_affected_dates)} 天")
        logger.info(f"   差值（周末和节假日）: {natural_days - len(all_affected_dates)} 天")
        
        # 验证确实是260个交易日
        logger.info("\n✅ 验证结果：")
        if len(all_affected_dates) == 260:
            logger.info("   ✅ 正确！使用的是260个交易日，不是自然日！")
        else:
            logger.warning(f"   ⚠️ 交易日数为 {len(all_affected_dates)}，期望260个")
        
        # 显示前几个和后几个日期
        logger.info("\n📅 日期范围详情：")
        logger.info(f"   前5个交易日: {all_affected_dates[:5]}")
        logger.info(f"   后5个交易日: {all_affected_dates[-5:]}")


if __name__ == "__main__":
    main()
