#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查当前系统状态，确认update需要处理的日期范围
"""
import sys
from pathlib import Path
from datetime import datetime, date

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from engines.raw.raw_engine import RawEngine
from core.path_guard import PathGuard
from core.logger import Logger
from core.state_manager import StateManager

logger = Logger.get_logger("check_update", "sandbox")


def check_tdx_dates(tdx_path: Path, data_type: str) -> date:
    """检查通达信源数据的最新日期"""
    txt_files = sorted(tdx_path.glob("*.txt"))
    if not txt_files:
        return None
    
    latest_date = None
    for txt_file in txt_files[:10]:
        try:
            with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
                lines = f.readlines()
            
            if len(lines) < 3:
                continue
            
            # 从后往前找有效日期
            for line in reversed(lines[2:]):
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) >= 1:
                    try:
                        date_str = parts[0]
                        current_date = datetime.strptime(date_str, "%Y/%m/%d").date()
                        if latest_date is None or current_date > latest_date:
                            latest_date = current_date
                        break
                    except:
                        continue
        except Exception:
            continue
    
    return latest_date


def check_system_raw_dates(freq: str) -> date:
    """检查系统raw数据的最新日期"""
    raw_path = PathGuard.get_raw_path(freq)
    
    if not raw_path.exists():
        return None
    
    year_dirs = sorted(raw_path.glob("year=*"), reverse=True)
    if not year_dirs:
        return None
    
    for year_dir in year_dirs:
        month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
        for month_dir in month_dirs:
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    import polars as pl
                    df = pl.read_parquet(data_file)
                    if "datetime" in df.columns:
                        latest_datetime = df['datetime'].max()
                        return latest_datetime.date()
                    elif "date" in df.columns:
                        latest_date = df['date'].max()
                        return latest_date
                except Exception:
                    continue
    
    return None


def main():
    logger.info("=" * 80)
    logger.info("检查系统当前状态")
    logger.info("=" * 80)
    
    # 检查日线
    tdx_daily_path = RawEngine._get_tdx_path("daily")
    tdx_latest_daily = check_tdx_dates(Path(tdx_daily_path), "daily")
    system_latest_daily = check_system_raw_dates("daily")
    
    logger.info("\n【日线数据】")
    logger.info(f"  通达信源最新日期: {tdx_latest_daily}")
    logger.info(f"  系统raw最新日期: {system_latest_daily}")
    if tdx_latest_daily and system_latest_daily:
        diff = (tdx_latest_daily - system_latest_daily).days
        logger.info(f"  差异: {diff} 天")
        if diff > 0:
            logger.info(f"  需要更新: {system_latest_daily} → {tdx_latest_daily}")
        else:
            logger.info(f"  系统数据已是最新")
    
    # 检查60分钟
    tdx_min5_path = RawEngine._get_tdx_path("min5")
    tdx_latest_min5 = check_tdx_dates(Path(tdx_min5_path), "min5")
    system_latest_min60 = check_system_raw_dates("min60")
    
    logger.info("\n【60分钟数据】")
    logger.info(f"  通达信源(5min)最新日期: {tdx_latest_min5}")
    logger.info(f"  系统raw(min60)最新日期: {system_latest_min60}")
    if tdx_latest_min5 and system_latest_min60:
        diff = (tdx_latest_min5 - system_latest_min60).days
        logger.info(f"  差异: {diff} 天")
        if diff > 0:
            logger.info(f"  需要更新: {system_latest_min60} → {tdx_latest_min5}")
        else:
            logger.info(f"  系统数据已是最新")
    
    # 检查StateManager状态
    logger.info("\n【状态管理】")
    StateManager.load()
    for key in ["raw_daily", "raw_min60", "factor_daily", "factor_min60", "cs_daily", "cs_min60", "datahub"]:
        last_update = StateManager.get_last_update(key)
        logger.info(f"  {key:15s}: {last_update or 'Never'}")
    
    logger.info("\n" + "=" * 80)


if __name__ == "__main__":
    main()
