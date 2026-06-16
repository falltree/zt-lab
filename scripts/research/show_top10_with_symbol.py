#!/usr/bin/env python3
"""
显示带股票代码的Top10！
"""

import polars as pl
from utils.logger import AlphaLogger

logger = AlphaLogger('top10_with_symbol')

logger.info('='*80)
logger.info('Top10股票（带真实股票代码）
logger.info('='*80)

# --- 第1步：加载symbol_index和stock_code的映射
logger.info('第1步：加载symbol索引映射...')

map_df = None
years = [2026]
dfs_maps = []
for year in years:
    for month in [1,2,3,4]:
        try:
            min60_path = f'storage/raw/min60/year={year}/month={month:02d}/data.parquet'
            df = pl.read_parquet(min60_path, columns=['stock_code', 'symbol_index'])
            df = df.unique(['symbol_index'])
            dfs_maps.append(df)
            break  # 只取有数据的第一个月
        except:
            pass

if dfs_maps:
    map_df = pl.concat(dfs_maps).unique('symbol_index')
    logger.info(f'映射表大小：{len(map_df)}个股票')

# --- 第2步：加载Top10预测结果
top10_path = 'storage/models/output/daily/alpha/lgb_ranker_2026_top10.parquet'
bottom10_path = 'storage/models/output/daily/alpha/lgb_ranker_2026_bottom10.parquet'

top10_df = pl.read_parquet(top10_path)
bottom10_df = pl.read_parquet(bottom10_path)

# --- 第3步：把stock_code关联回去
if map_df is not None:
    logger.info('关联股票代码...')
    top10_df = top10_df.join(map_df, on='symbol_index', how='left')
    bottom10_df = bottom10_df.join(map_df, on='symbol_index', how='left')
else:
    logger.warning('没有找到映射，只有symbol_index')

# --- 显示！
print('\n' + '='*80)
print('🏆 Top 10（做多）')
print('='*80)
print('股票代码 | 日期         | Score        | 未来收益')
print('-'*80)
for row in top10_df.iter_rows(named=True):
    stock_code = row.get('stock_code', row.get('symbol', row.get('symbol_index', 'N/A'))
    print(f'{stock_code:10} | {str(row['date']).split('T')[0]:10} | {row['score']:10.4f} | {row['label']:10.4f}')

print('\n' + '='*80)
print('📉 Top 10（做空）')
print('='*80)
print('股票代码 | 日期         | Score        | 未来收益')
print('-'*80)
for row in bottom10_df.iter_rows(named=True):
    stock_code = row.get('stock_code', row.get('symbol', row.get('symbol_index', 'N/A'))
    print(f'{stock_code:10} | {str(row['date']).split('T')[0]:10} | {row['score']:10.4f} | {row['label']:10.4f}')

print('='*80)
logger.info('完成！')
