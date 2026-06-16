#!/usr/bin/env python3
"""
预测2026-04最新数据的Top20
"""

import polars as pl
import os
import numpy as np
from utils.logger import AlphaLogger

logger = AlphaLogger('predict')
logger.info('='*80)
logger.info('预测2026-04最新数据的Top20')
logger.info('='*80)

# 1. 初始化TrainHub和引擎
from trainhub import TrainHub
from trainer.event_engine_v3 import EventEngineV3
from trainer.continuous_alpha_generator import ContinuousAlphaGenerator
from trainer.alpha_continuous import AlphaContinuous
from trainer.lgb_ranker import LGBRanker

th = TrainHub()

# 2. 加载2026-04的CS数据
logger.info('加载2026-04数据...')
df_pred = th.loader._load_single_period('daily', years=[2026])

if df_pred is None:
    logger.error('加载失败！')
    exit(1)

# 只保留2026-04的数据
logger.info(f'原始数据量: {len(df_pred)}')
# 筛选到2026-04-01到2026-04-30
df_pred = df_pred.filter(
    (pl.col('date') >= pl.datetime(2026, 4, 1)) &
    (pl.col('date') <= pl.datetime(2026, 4, 30))
)
logger.info(f'2026-04数据量: {len(df_pred)}')

# 3. 生成事件
logger.info('生成事件...')
event_engine = EventEngineV3()
df_pred = event_engine.generate(df_pred)

# 4. 生成alpha
logger.info('生成连续alpha...')
alpha_gen = ContinuousAlphaGenerator()
df_pred = alpha_gen.generate(df_pred)

# 5. 加载模型
logger.info('加载LGB模型...')
model_path = 'storage/models/output/daily/alpha/lgb_ranker_2025_model.txt'
ranker = LGBRanker()
ranker.load_model(model_path)

# 6. 标准化alpha（只使用训练时的6个特征）
logger.info('标准化...')
selected_alpha_cols = [
    'a_rsi_oversold_zl6',
    'a_exhaust_adx',
    'a_oversold_zl3',
    'a_break_macd',
    'a_break_vol',
    'a_break_60d_vol_ratio'
]
logger.info(f'使用训练特征: {selected_alpha_cols}')
alpha_cont = AlphaContinuous(scale=True)
df_pred = alpha_cont.transform(df_pred, alpha_cols=selected_alpha_cols)

# 7. 预测score
logger.info('预测score...')
ranker.selected_features = selected_alpha_cols
df_pred = ranker.predict(df_pred)

# 8. 加载stock_code映射
logger.info('加载股票代码映射...')
map_df = None
factors_path = 'storage/factors/min60'
for y_dir in sorted(os.listdir(factors_path), reverse=True):
    if y_dir.startswith('year='):
        year_path = os.path.join(factors_path, y_dir)
        for m_dir in sorted(os.listdir(year_path), reverse=True):
            if m_dir.startswith('month='):
                m_path = os.path.join(year_path, m_dir)
                try:
                    df = pl.read_parquet(m_path, columns=['symbol_index', 'stock_code'])
                    df = df.unique(['symbol_index'])
                    map_df = df
                    logger.info(f'从 {y_dir}/{m_dir} 加载映射，共 {len(map_df)} 个股票')
                    break
                except:
                    continue
        if map_df is not None:
            break

# 9. 找到最新日期
latest_date = df_pred.select(pl.col('date').max()).item()
logger.info(f'最新预测日期: {latest_date}')
df_latest = df_pred.filter(pl.col('date') == latest_date)
logger.info(f'最新数据量: {len(df_latest)}')

# 10. 排序，输出Top20
top20 = df_latest.sort('score', descending=True).head(20)

# 关联stock_code
if map_df is not None:
    top20 = top20.join(map_df, on='symbol_index', how='left')

# 显示
print('\n' + '='*80)
print('🏆 Top20（做多，Score最高）')
print('='*80)
print('排名 | 股票代码   | 日期         | Score        ')
print('-'*80)
for i, row in enumerate(top20.iter_rows(named=True), 1):
    stock = row.get('stock_code', row.get('symbol_index', 'N/A'))
    d_str = str(row['date']).split('T')[0]
    print(f'{i:4} | {stock:10} | {d_str:10} | {row['score']:10.4f}')

# 保存
save_path = 'storage/models/output/daily/alpha/lgb_ranker_top20_202604.parquet'
top20.write_parquet(save_path)
logger.info(f'结果已保存: {save_path}')

print('='*80)
logger.info('完成！')
