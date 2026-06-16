
"""快速测试结构化Alpha生成系统"""

import pandas as pd
import numpy as np
import polars as pl
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from alpha_engine_v2 import CONFIG, AlphaGenerator, select
import time

logger = AlphaLogger('test_structured_alpha')

def get_raw_factors():
    return [
        'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
        'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
        'mb', 'ub', 'lb', 'bb', 'band_width',
        'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
        'vol', 'mavol5', 'mavol35',
        'dif', 'dea', 'macd',
        'mtm', 'mtmma',
        'cci',
        'pdi', 'mdi', 'adx',
        'br', 'ar',
        'cr',
        'vr',
        'psy',
        'adtm',
        'k', 'd', 'j',
        'rsi1', 'rsi2', 'rsi3'
    ]

def polars_to_pandas_multiindex(df, factor_cols):
    pdf = df.select(['date', 'symbol_index'] + factor_cols).to_pandas()
    pdf['date'] = pd.to_datetime(pdf['date'])
    pdf = pdf.set_index(['date', 'symbol_index']).sort_index()
    return pdf

def test_small_batch():
    """小批量测试"""
    print("="*80)
    print("结构化Alpha自动生成系统 - 快速测试")
    print("="*80)
    
    config = load_config()
    loader = Loader(config)
    
    # 加载3个月的数据做测试
    print("\nStep 1: 加载测试数据...")
    df = loader._load_single_period('daily', years=[2024])
    if df is None:
        print("无法加载数据！")
        return
    
    # 只取前3个月
    df = df.with_columns([
        pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
    ])
    months = sorted(df['year_month'].unique())[:3]
    df = df.filter(pl.col('year_month').is_in(months))
    
    df = df.with_columns([
        (pl.col('close').shift(-20) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
    ])
    
    print(f"  测试数据: {len(df):,} 条记录")
    
    # 准备数据
    print("\nStep 2: 准备因子数据...")
    raw_factors = get_raw_factors()
    factor_df = polars_to_pandas_multiindex(df, raw_factors)
    ret_series = polars_to_pandas_multiindex(df, ['future_return'])['future_return']
    
    common_idx = factor_df.index.intersection(ret_series.index)
    factor_df = factor_df.loc[common_idx]
    ret_series = ret_series.loc[common_idx]
    
    print(f"  有效样本: {len(factor_df)}")
    
    # 生成少量Alpha测试
    print("\nStep 3: 生成Alpha候选...")
    start = time.time()
    generator = AlphaGenerator(factor_df)
    alphas = generator.generate_batch(200)  # 生成200个用于快速测试
    gen_time = time.time() - start
    print(f"  生成200个Alpha: {gen_time:.1f}秒")
    
    # 筛选
    print("\nStep 4: 筛选有效Alpha...")
    start = time.time()
    selected = select(alphas, ret_series)
    sel_time = time.time() - start
    print(f"  筛选完成: {sel_time:.1f}秒")
    print(f"  有效Alpha: {len(selected)}个")
    
    if selected:
        print("\n🏆 Top 5 Alpha:")
        for i, r in enumerate(selected[:5]):
            print(f"  {i+1:2d}. IC={r['ic']:+.4f}, IR={r['ir']:.4f}, 正率={r['pos']:.2%}")
        
        # 计算最终Alpha
        alphas_list = [r['alpha'] for r in selected]
        alpha_final = pd.concat(alphas_list, axis=1).mean(axis=1)
        
        # 计算最终Alpha的IC
        common_idx_final = alpha_final.index.intersection(ret_series.index)
        ic_final = alpha_final.loc[common_idx_final].corr(ret_series.loc[common_idx_final])
        
        print(f"\n🎯 最终合成Alpha IC: {ic_final:+.4f}")
    
    print("\n" + "="*80)
    print("测试完成！")
    print("="*80)

if __name__ == '__main__':
    test_small_batch()
