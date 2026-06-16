"""Permutation Test - 验证是否存在数据泄露或过拟合"""

import pandas as pd
import numpy as np
import polars as pl
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from alpha_engine_v2 import AlphaGenerator, select
import time

logger = AlphaLogger('permutation_test')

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

def permutation_test():
    """Permutation Test - 打乱标签后测试IC"""
    print("="*80)
    print("Permutation Test - 检验数据泄露或过拟合")
    print("="*80)
    
    config = load_config()
    loader = Loader(config)
    
    # 加载数据
    print("\nStep 1: 加载测试数据...")
    df = loader._load_single_period('daily', years=[2024])
    if df is None:
        print("无法加载数据！")
        return
    
    # 只取前2个月做快速测试
    df = df.with_columns([
        pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
    ])
    months = sorted(df['year_month'].unique())[:2]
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
    
    # ========== 测试1: 真实标签 ==========
    print("\n" + "="*60)
    print("【测试1】真实标签 (Real Labels)")
    print("="*60)
    
    generator = AlphaGenerator(factor_df)
    alphas_real = generator.generate_batch(100)
    
    selected_real = select(alphas_real, ret_series)
    print(f"  有效Alpha数: {len(selected_real)}")
    
    if selected_real:
        ic_real = np.mean([r['ic'] for r in selected_real])
        ir_real = np.mean([r['ir'] for r in selected_real])
        print(f"  平均IC: {ic_real:+.4f}")
        print(f"  平均IR: {ir_real:+.4f}")
        for i, r in enumerate(selected_real[:3]):
            print(f"  Top{i+1}: IC={r['ic']:+.4f}, IR={r['ir']:.4f}")
    
    # ========== 测试2: 打乱标签 ==========
    print("\n" + "="*60)
    print("【测试2】打乱标签 (Shuffled Labels)")
    print("="*60)
    
    ret_shuffled = ret_series.sample(frac=1.0, replace=False)
    ret_shuffled.index = ret_series.index
    
    selected_shuffled = select(alphas_real, ret_shuffled)
    print(f"  有效Alpha数: {len(selected_shuffled)}")
    
    if selected_shuffled:
        ic_shuffled = np.mean([r['ic'] for r in selected_shuffled])
        ir_shuffled = np.mean([r['ir'] for r in selected_shuffled])
        print(f"  平均IC: {ic_shuffled:+.4f}")
        print(f"  平均IR: {ir_shuffled:+.4f}")
        for i, r in enumerate(selected_shuffled[:3]):
            print(f"  Top{i+1}: IC={r['ic']:+.4f}, IR={r['ir']:.4f}")
    
    # ========== 结果判断 ==========
    print("\n" + "="*60)
    print("【结果判断】")
    print("="*60)
    
    if selected_real and selected_shuffled:
        print(f"\n真实标签平均IC: {ic_real:+.4f}")
        print(f"打乱标签平均IC: {ic_shuffled:+.4f}")
        
        if ic_shuffled > 0.02:
            print("\n❌ 严重警告：打乱标签后IC仍然很高！")
            print("   → 这表明存在严重的数据泄露或过拟合问题")
        elif ic_shuffled > 0.005:
            print("\n⚠️  警告：打乱标签后IC仍然可观")
            print("   → 存在一定程度的选择偏差或弱泄露")
        else:
            print("\n✅ 正常：打乱标签后IC接近零")
            print("   → 系统基本正常")
        
        if ic_real > 0.05 and ic_shuffled < 0.01:
            print("\n✅ 良好：真实IC显著高于打乱后IC")
            print("   → Alpha系统具有真实的预测能力")
        elif ic_real > 0.08:
            print("\n⚠️  警告：IC过高(>0.08)，可能存在泄露")
            print("   → 请检查: 1) future_return是否正确 2) rolling是否shift")
        elif ic_real < 0.02:
            print("\n⚠️  警告：IC过低(<0.02)")
            print("   → Alpha信号较弱，可能需要优化结构")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    permutation_test()
