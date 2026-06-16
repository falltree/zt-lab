#!/usr/bin/env python3
"""
输出Top10股票 - 使用LGB Ranker模型
"""

import polars as pl
from utils.logger import AlphaLogger
from trainhub import TrainHub
from trainer.event_engine_v3 import EventEngineV3
from trainer.continuous_alpha_generator import ContinuousAlphaGenerator
from trainer.alpha_continuous import AlphaContinuous
from trainer.lgb_ranker import LGBRanker
import gc

logger = AlphaLogger('top10')

logger.info("=" * 80)
logger.info("输出Top10股票 - LGB Ranker模型")
logger.info("=" * 80)

# === 初始化 ===
th = TrainHub()
model_path = "storage/models/output/daily/alpha/lgb_ranker_2025_model.txt"

# === 1. 加载2026年数据 ===
logger.info("1. 加载2026年数据")
df_2026 = th.loader._load_single_period('daily', years=[2026])

if df_2026 is None:
    logger.error("加载数据失败")
    exit(1)

logger.info(f"数据加载完成: {len(df_2026)} 条记录")

# === 2. 构建Label (只用于对齐，不参与训练) ===
logger.info("2. 构建Label")
if 'label' not in df_2026.columns:
    if 'future_return' not in df_2026.columns and 'close' in df_2026.columns:
        df_2026 = df_2026.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0).over('symbol_index').alias('future_return')
        ])
    df_2026 = df_2026.with_columns([pl.col('future_return').alias('label')])

# === 3. 生成连续事件 ===
logger.info("3. 生成连续事件")
event_engine = EventEngineV3()
df_2026 = event_engine.generate(df_2026)

# === 4. 生成连续Alpha ===
logger.info("4. 生成连续Alpha")
alpha_gen = ContinuousAlphaGenerator()
df_2026 = alpha_gen.generate(df_2026)

# === 5. Alpha连续化标准化 ===
logger.info("5. Alpha连续化标准化")
alpha_cols = [c for c in df_2026.columns if c.startswith("a_")]
alpha_cont = AlphaContinuous(scale=True)
df_2026 = alpha_cont.transform(df_2026, alpha_cols=alpha_cols)

# === 6. 加载模型 ===
logger.info("6. 加载模型")
ranker = LGBRanker()
ranker.load_model(model_path)

# === 7. 预测Score ===
logger.info("7. 预测Score")
df_2026 = ranker.predict(df_2026)

# === 8. 找到最新日期 ===
logger.info("8. 找到最新日期")
latest_date = df_2026.select(pl.col('date').max()).item()
logger.info(f"最新交易日: {latest_date}")

# === 9. 筛选最新日期的股票，按Score降序排列 ===
logger.info("9. 筛选Top10股票")
df_latest = df_2026.filter(pl.col('date') == latest_date)
df_top10 = df_latest.select(['date', 'symbol_index', 'score', 'label']).sort('score', descending=True).limit(10)

logger.info("=" * 80)
logger.info("=== Top 10 股票 (Score最高) ===")
logger.info("=" * 80)
print(df_top10.to_pandas())

# === 10. 保存Top10 ===
top10_path = "storage/models/output/daily/alpha/lgb_ranker_2026_top10.parquet"
df_top10.write_parquet(top10_path)
logger.info(f"Top10数据已保存到: {top10_path}")

logger.info("=" * 80)
logger.info("完成！")
logger.info("=" * 80)
