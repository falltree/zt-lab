#!/usr/bin/env python3
"""
训练2025模型，然后预测2026-04数据，输出Top20
"""

import polars as pl
import os
import gc
import numpy as np
from utils.logger import AlphaLogger
from trainhub import TrainHub
from trainer.event_engine_v3 import EventEngineV3
from trainer.continuous_alpha_generator import ContinuousAlphaGenerator
from trainer.alpha_continuous import AlphaContinuous
from trainer.rank_label import RankLabel
from trainer.lgb_ranker import LGBRanker
from trainer.alpha_audit import AlphaAudit
from trainer.ic_engine_v4 import ICEngineV4

logger = AlphaLogger('full_pipeline')
logger.info('='*80)
logger.info('完整流程：训练2025 + 预测2026-04')
logger.info('='*80)

# ============================ 第1步：训练2025模型 ============================
logger.info('第1步：训练模型...')
th = TrainHub()

# 1.1 加载训练数据
df_train = th.loader._load_single_period('daily', years=[2025])
logger.info(f'训练数据量: {len(df_train)}')

# 1.2 构造label
if 'label' not in df_train.columns:
    if 'future_return' not in df_train.columns and 'close' in df_train.columns:
        df_train = df_train.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0).over('symbol_index').alias('future_return')
        ])
    df_train = df_train.with_columns([pl.col('future_return').alias('label')])

# 1.3 生成事件
event_engine = EventEngineV3()
df_train = event_engine.generate(df_train)

# 1.4 生成alpha
alpha_gen = ContinuousAlphaGenerator()
df_train = alpha_gen.generate(df_train)

# 1.5 审计alpha（筛选好的alpha）
ic_engine = ICEngineV4(use_rank_ic=True)
alpha_cols = [c for c in df_train.columns if c.startswith('a_')]
ic_df = ic_engine.compute(df_train, alpha_cols)
alpha_auditor = AlphaAudit()
audit_result = alpha_auditor.audit_with_multi_round_combo(df_train, ic_df)
final_alphas = audit_result['final_alphas']['alpha'].to_list()
selected_alpha_cols = final_alphas if len(final_alphas) >= 3 else ic_df.sort('ic_ir', descending=True).head(10)['alpha'].to_list()
logger.info(f'筛选后alpha数量: {len(selected_alpha_cols)}')

# 1.6 alpha连续化
alpha_cont = AlphaContinuous(scale=True)
df_train = alpha_cont.transform(df_train, alpha_cols=selected_alpha_cols)

# 1.7 构造rank label
rank_label = RankLabel(rank_method='dense', normalize=True)
df_train = rank_label.build(df_train, label_col='label')
df_train = df_train.sort(['date', 'symbol_index'])

# 1.8 计算特征ic
feature_ic_scores = dict(zip(ic_df['alpha'].to_list(), ic_df['ic_mean'].to_list()))

# 1.9 训练LGB
ranker = LGBRanker(
    use_gpu=False,
    feature_ic_threshold=0.003,
    min_data_in_leaf=200,
    max_depth=6,
    learning_rate=0.05,
    num_boost_round=100
)
feature_importance = ranker.fit(
    df_train,
    label_col='rank_label_norm_rev',
    feature_cols=selected_alpha_cols,
    feature_ic_scores=feature_ic_scores
)
logger.info('模型训练完成！')

gc.collect()

# ============================ 第2步：预测2026-04 ============================
logger.info('第2步：预测2026-04...')

# 2.1 加载预测数据
df_pred = th.loader._load_single_period('daily', years=[2026])
logger.info(f'预测原始数据量: {len(df_pred)}')

# 2.2 只保留2026-04
df_pred = df_pred.filter(
    (pl.col('date') >= pl.datetime(2026, 4, 1)) &
    (pl.col('date') <= pl.datetime(2026, 4, 30))
)
logger.info(f'2026-04数据量: {len(df_pred)}')

# 2.3 生成事件
df_pred = event_engine.generate(df_pred)

# 2.4 生成alpha
df_pred = alpha_gen.generate(df_pred)

# 2.5 标准化alpha（只保留训练时的alpha列）
df_pred = alpha_cont.transform(df_pred, alpha_cols=selected_alpha_cols)

# 2.6 预测score
df_pred = ranker.predict(df_pred)

# ============================ 第3步：输出Top20 ============================
logger.info('第3步：生成Top20...')

# 3.1 加载stock_code映射（包含完整的股票信息）
map_df = None
factors_path = 'storage/factors/min60'
for y_dir in sorted(os.listdir(factors_path), reverse=True):
    if y_dir.startswith('year='):
        year_path = os.path.join(factors_path, y_dir)
        for m_dir in sorted(os.listdir(year_path), reverse=True):
            if m_dir.startswith('month='):
                m_path = os.path.join(year_path, m_dir)
                try:
                    # 加载更多列，看有没有股票名称
                    df = pl.read_parquet(m_path, n_rows=10)
                    cols = [c for c in df.columns if 'stock' in c or 'code' in c or 'symbol' in c or 'name' in c]
                    logger.info(f'可用列: {cols}')
                    
                    # 加载股票映射
                    df = pl.read_parquet(m_path, columns=['symbol_index', 'stock_code'])
                    df = df.unique(['symbol_index'])
                    map_df = df
                    logger.info(f'从 {y_dir}/{m_dir} 加载映射，共 {len(map_df)} 个股票')
                    break
                except:
                    continue
        if map_df is not None:
            break

# 3.2 找到最新日期
latest_date = df_pred.select(pl.col('date').max()).item()
logger.info(f'最新预测日期: {latest_date}')
df_latest = df_pred.filter(pl.col('date') == latest_date)
logger.info(f'最新数据量: {len(df_latest)}')

# 3.3 排序，先关联股票代码，再过滤北交所股票
top_sorted = df_latest.sort('score', descending=True)

if map_df is not None:
    top_sorted = top_sorted.join(map_df, on='symbol_index', how='left')
    
    # 过滤北交所股票（股票代码8开头的）
    top_sorted = top_sorted.filter(
        ~(pl.col('stock_code').str.starts_with('8'))
    )
    
    logger.info(f'过滤北交所股票后: {len(top_sorted)} 个股票')

top20 = top_sorted.head(20)

# 3.4 显示
print('\n' + '='*80)
print('🏆 Top20（做多，Score最高）（已排除北交所）')
print('='*80)
print('排名 | 股票代码   | 日期         | Score        ')
print('-'*80)
for i, row in enumerate(top20.iter_rows(named=True), 1):
    stock = row.get('stock_code', row.get('symbol_index', 'N/A'))
    d_str = str(row['date']).split('T')[0]
    print(f'{i:4} | {stock:10} | {d_str:10} | {row['score']:10.4f}')

# 3.5 保存
save_path = 'storage/models/output/daily/alpha/lgb_ranker_top20_202604.parquet'
top20.write_parquet(save_path)
logger.info(f'结果已保存: {save_path}')

print('='*80)
logger.info('完成！')
