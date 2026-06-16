#!/usr/bin/env python3
"""
生成并存储所有历史标签到Label Store
按蓝图设计：Label Store应该独立存储标签数据
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import polars as pl
from core.logger import Logger
from trainer.model.label_store import LabelStore
from trainer.model.label_engineering import LabelEngineering

logger = Logger.get_logger("generate_labels", "trainhub")


def generate_and_store_daily_labels():
    """生成并存储日线标签"""
    logger.info("=" * 80)
    logger.info("Generating Daily Labels...")
    logger.info("=" * 80)
    
    from trainer.loader import load_cs_latest
    from core.path_guard import PathGuard
    import polars as pl
    
    # 加载CS数据
    logger.info("Loading CS data...")
    daily_cs = load_cs_latest('daily', n_days=999999)  # 加载所有数据
    
    if daily_cs is None or daily_cs.is_empty():
        logger.error("Failed to load daily CS data")
        return
    
    logger.info(f"Loaded {len(daily_cs)} records from {daily_cs['date'].min()} to {daily_cs['date'].max()}")
    
    # 从raw数据加载close价格
    logger.info("Loading close prices from raw data...")
    raw_path = PathGuard.get_raw_path("daily")
    
    # 收集所有raw parquet文件
    raw_files = list(raw_path.glob("year=*/month=*/data.parquet"))
    if not raw_files:
        logger.error("No raw daily data found")
        return
    
    # 加载raw数据并提取close
    raw_dfs = []
    for file in sorted(raw_files):
        try:
            df = pl.read_parquet(file, columns=['symbol', 'date', 'close'])
            raw_dfs.append(df)
        except Exception as e:
            logger.warning(f"Error reading {file}: {e}")
    
    if raw_dfs:
        close_df = pl.concat(raw_dfs)
        logger.info(f"Loaded {len(close_df)} close prices")
        
        # 合并close到CS数据
        daily_cs = daily_cs.join(close_df, on=['symbol', 'date'], how='left')
        logger.info(f"Added close column: {daily_cs['close'].null_count()} nulls")
    
    # 生成标签
    logger.info("Building labels...")
    label_engine = LabelEngineering(close_col='close')
    label_df = label_engine.build_all_labels(daily_cs)
    
    # 存储到Label Store
    logger.info("Saving to Label Store...")
    label_store = LabelStore()
    label_store.save_labels(label_df, freq='daily')
    
    logger.info("Daily labels generated and stored successfully!")


def generate_and_store_min60_labels():
    """生成并存储60分钟标签"""
    logger.info("=" * 80)
    logger.info("Generating Min60 Labels...")
    logger.info("=" * 80)
    
    from trainer.loader import load_cs_latest
    
    # 加载CS数据
    logger.info("Loading CS data...")
    min60_cs = load_cs_latest('min60', n_days=999999)
    
    if min60_cs is None or min60_cs.is_empty():
        logger.warning("Failed to load min60 CS data")
        return
    
    logger.info(f"Loaded {len(min60_cs)} records")
    
    # 检查是否需要加载close列
    if 'close' not in min60_cs.columns:
        logger.info("Loading raw data for close prices...")
        from trainer.loader import load_raw_data
        
        # 加载分钟原始数据
        raw_df = load_raw_data('min60')
        if raw_df is not None:
            # 提取symbol, date, close
            close_df = raw_df.select(['symbol', 'date', 'close'])
            # 合并到CS数据
            min60_cs = min60_cs.join(close_df, on=['symbol', 'date'], how='left')
    
    # 生成标签
    logger.info("Building labels...")
    label_engine = LabelEngineering(close_col='close')
    label_df = label_engine.build_all_labels(min60_cs)
    
    # 存储到Label Store
    logger.info("Saving to Label Store...")
    label_store = LabelStore()
    label_store.save_labels(label_df, freq='min60')
    
    logger.info("Min60 labels generated and stored successfully!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate and store labels')
    parser.add_argument('--freq', choices=['daily', 'min60', 'all'], default='all',
                        help='Frequency to generate labels for')
    
    args = parser.parse_args()
    
    if args.freq in ['daily', 'all']:
        generate_and_store_daily_labels()
    
    if args.freq in ['min60', 'all']:
        generate_and_store_min60_labels()
    
    logger.info("=" * 80)
    logger.info("Label generation complete!")
    logger.info("=" * 80)
