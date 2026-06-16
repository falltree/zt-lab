"""Alpha Engine v3 - 工业级系统验证"""

import pandas as pd
import numpy as np
import polars as pl
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from alpha_engine_v3 import AlphaGeneratorV3, SelectorV3, permutation_test
import time

logger = AlphaLogger('alpha_v3_test')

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

def run_test():
    print("="*80)
    print("Alpha Engine v3 - 工业级系统验证")
    print("="*80)
    
    config = load_config()
    loader = Loader(config)
    
    print("\nStep 1: 加载数据（使用更多月份）...")
    df = loader._load_single_period('daily', years=[2024])
    if df is None:
        print("加载失败！")
        return
    
    # 使用6个月的数据
    df = df.with_columns([
        pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
    ])
    months = sorted(df['year_month'].unique())[:6]
    df = df.filter(pl.col('year_month').is_in(months))
    
    df = df.with_columns([
        (pl.col('close').shift(-20) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
    ])
    
    print(f"数据量: {len(df):,}, 月份: {len(months)}")
    
    # 准备数据
    print("\nStep 2: 准备因子数据...")
    raw_factors = get_raw_factors()
    
    pdf = df.select(['date', 'symbol_index'] + raw_factors + ['future_return']).to_pandas()
    pdf['date'] = pd.to_datetime(pdf['date'])
    pdf = pdf.set_index(['date', 'symbol_index']).sort_index()
    
    factor_df = pdf[raw_factors]
    ret_series = pdf['future_return']
    
    # 对齐
    common_idx = factor_df.index.intersection(ret_series.index)
    factor_df = factor_df.loc[common_idx]
    ret_series = ret_series.loc[common_idx]
    
    print(f"有效样本: {len(factor_df)}")
    print(f"日期数: {factor_df.index.get_level_values(0).nunique()}")
    
    # 生成Alpha
    print("\nStep 3: 生成候选Alpha...")
    gen = AlphaGeneratorV3(factor_df)
    print(f"有效因子数: {len(gen.valid_factors)}")
    
    alphas = []
    for _ in range(200):
        alpha = gen.build_simple_alpha(n_factors=2)
        if alpha is not None:
            alphas.append(alpha)
    
    print(f"生成Alpha数: {len(alphas)}")
    
    # 筛选
    print("\nStep 4: 筛选Alpha...")
    selector = SelectorV3()
    
    start = time.time()
    selected = selector.select(alphas, ret_series, max_final=10)
    elapsed = time.time() - start
    
    print(f"筛选耗时: {elapsed:.1f}秒")
    print(f"有效Alpha数: {len(selected)}")
    
    if selected:
        print("\n🏆 有效Alpha:")
        for i, r in enumerate(selected):
            print(f"  {i+1:2d}. IC={r['ic']:+.4f}, IR={r['ir']:.4f}, 正率={r['pos_rate']:.1%}, 天数={r['n_days']}")
    else:
        print("\n⚠️  无有效Alpha！请检查筛选标准是否过严")
    
    # Permutation Test
    print("\nStep 5: Permutation Test...")
    ret_shuffled = ret_series.sample(frac=1.0, replace=False)
    ret_shuffled.index = ret_series.index
    
    results_real, results_shuffled = permutation_test(alphas, ret_series, ret_shuffled, selector)
    
    # 总结
    print("\n" + "="*80)
    print("【总结】")
    print("="*80)
    
    if selected:
        avg_ic = np.mean([r['ic'] for r in selected])
        avg_ir = np.mean([r['ir'] for r in selected])
        avg_pos = np.mean([r['pos_rate'] for r in selected])
        
        print(f"\n有效Alpha数: {len(selected)}")
        print(f"平均IC: {avg_ic:+.4f} (目标: 0.01-0.05)")
        print(f"平均IR: {avg_ir:+.4f} (目标: 0.2-0.6)")
        print(f"平均正率: {avg_pos:.1%}")
        
        if avg_ic > 0.08:
            print("\n⚠️  警告：IC仍然过高，请检查")
        elif avg_ic > 0.05:
            print("\n⚠️  IC偏高，可能有弱泄露")
        elif avg_ic < 0.01:
            print("\n⚠️  IC偏低，信号较弱")
        else:
            print("\n✅ IC在合理范围内")
    else:
        print("\n❌ 无有效Alpha，系统需要调整")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    run_test()
