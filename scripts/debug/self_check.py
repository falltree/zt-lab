#!/usr/bin/env python3
"""
快速自检脚本 - 检查问题
"""

import polars as pl
from utils.logger import AlphaLogger
from trainhub import TrainHub

logger = AlphaLogger('self_check')

logger.info("=" * 80)
logger.info("执行快速自检")
logger.info("=" * 80)

th = TrainHub()
loader = th.loader

# === 加载数据 ===
logger.info("1. 加载数据")
df = loader._load_single_period('daily', years=[2023, 2024])

logger.info(f"原始数据列: {df.columns}")
logger.info(f"数据shape: {df.shape}")

# === 检查1: label ===
logger.info("\n2. 检查Label")
if 'label' in df.columns:
    stats = df.select([
        pl.min("label").alias("min_label"),
        pl.max("label").alias("max_label"),
        pl.mean("label").alias("mean_label"),
        pl.std("label").alias("std_label")
    ])
    logger.info(stats)
elif 'future_return' in df.columns:
    stats = df.select([
        pl.min("future_return").alias("min_return"),
        pl.max("future_return").alias("max_return"),
        pl.mean("future_return").alias("mean_return"),
        pl.std("future_return").alias("std_return")
    ])
    logger.info(stats)

# === 检查2: 前10条 ===
logger.info("\n3. 前10条label")
if 'label' in df.columns:
    show = df.select(["date", "symbol_index", "label"]).head(10)
elif 'future_return' in df.columns:
    show = df.select(["date", "symbol_index", "future_return"]).head(10)
logger.info(show)

# === 检查3: 每天股票数 ===
logger.info("\n4. 每天股票数")
count_by_date = df.groupby("date").agg(pl.count()).sort("date")
logger.info(count_by_date.head(10))

# === 检查4: 列是否有 future return ===
logger.info("\n5. 数据所有列:")
logger.info(df.columns)

logger.info("=" * 80)
logger.info("自检完成")
logger.info("=" * 80)
