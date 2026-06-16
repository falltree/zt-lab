#!/usr/bin/env python3
"""
从已保存的预测结果提取Top10股票
"""

import polars as pl
from utils.logger import AlphaLogger

logger = AlphaLogger('top10')

logger.info("=" * 80)
logger.info("从保存的结果提取Top10股票")
logger.info("=" * 80)

# === 1. 加载保存的预测结果 ===
result_path = "storage/models/output/daily/alpha/lgb_ranker_2025_test_2026.parquet"
logger.info(f"1. 加载预测结果: {result_path}")

df_result = pl.read_parquet(result_path)
logger.info(f"数据加载完成: {len(df_result)} 条记录")

# === 2. 找到最新日期 ===
logger.info("2. 找到最新日期")
latest_date = df_result.select(pl.col('date').max()).item()
logger.info(f"最新交易日: {latest_date}")

# === 3. 筛选最新日期的股票，按Score降序排列 ===
logger.info("3. 筛选Top10股票")
df_latest = df_result.filter(pl.col('date') == latest_date)
df_top10 = df_latest.select(['date', 'symbol_index', 'score', 'label']).sort('score', descending=True).limit(10)

logger.info("\n" + "=" * 80)
logger.info("=== Top 10 股票 (Score最高) ===")
logger.info("=" * 80)
print(df_top10.to_pandas())

logger.info("\n" + "=" * 80)
logger.info("=== Top 10 股票 (Score最低) (做空参考) ===")
logger.info("=" * 80)
df_bottom10 = df_latest.select(['date', 'symbol_index', 'score', 'label']).sort('score', descending=False).limit(10)
print(df_bottom10.to_pandas())

# === 4. 保存 ===
top10_path = "storage/models/output/daily/alpha/lgb_ranker_2026_top10.parquet"
bottom10_path = "storage/models/output/daily/alpha/lgb_ranker_2026_bottom10.parquet"

df_top10.write_parquet(top10_path)
df_bottom10.write_parquet(bottom10_path)

logger.info(f"\nTop10已保存到: {top10_path}")
logger.info(f"Bottom10已保存到: {bottom10_path}")

logger.info("=" * 80)
logger.info("完成！")
logger.info("=" * 80)
