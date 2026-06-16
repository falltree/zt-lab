"""深入分析 - 为什么Alpha组合后IC异常高"""

import pandas as pd
import numpy as np
import polars as pl
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from alpha_engine_v2.feature_ops import ts_diff, ts_decay
from alpha_engine_v2.event_ops import soft_cross, soft_extreme
import time

logger = AlphaLogger('analysis')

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

def deep_analysis():
    print("="*80)
    print("深入分析 - 为什么Alpha组合后IC异常高")
    print("="*80)
    
    config = load_config()
    loader = Loader(config)
    
    print("\n加载数据...")
    df = loader._load_single_period('daily', years=[2024])
    if df is None:
        return
    
    df = df.with_columns([
        pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
    ])
    months = sorted(df['year_month'].unique())[:1]
    df = df.filter(pl.col('year_month').is_in(months))
    
    df = df.with_columns([
        (pl.col('close').shift(-20) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
    ])
    
    print(f"数据量: {len(df):,}")
    
    # 转换为Pandas MultiIndex
    pdf = df.select(['date', 'symbol_index'] + get_raw_factors()[:15] + ['future_return']).to_pandas()
    pdf['date'] = pd.to_datetime(pdf['date'])
    pdf = pdf.set_index(['date', 'symbol_index']).sort_index()
    
    print("\n" + "="*60)
    print("【分析1】异常因子诊断")
    print("="*60)
    
    # 检查jqd因子
    print("\njqd因子分析:")
    jqd = pdf['jqd'].dropna()
    ret = pdf['future_return'].dropna()
    
    common_idx = jqd.index.intersection(ret.index)
    jqd_aligned = jqd.loc[common_idx]
    ret_aligned = ret.loc[common_idx]
    
    ic_by_date = jqd_aligned.groupby(level=0).corr(ret_aligned)
    print(f"  日均IC序列长度: {len(ic_by_date)}")
    print(f"  日均IC均值: {ic_by_date.mean():+.4f}")
    print(f"  日均IC std: {ic_by_date.std():.4f}")
    print(f"  日均IC > 0.2的天数: {(ic_by_date > 0.2).sum()}")
    print(f"  日均IC < -0.2的天数: {(ic_by_date < -0.2).sum()}")
    
    # 检查zl3因子
    print("\nzl3因子分析:")
    zl3 = pdf['zl3'].dropna()
    zl3_aligned = zl3.loc[common_idx]
    ic_zl3 = zl3_aligned.groupby(level=0).corr(ret_aligned)
    print(f"  日均IC均值: {ic_zl3.mean():+.4f}")
    
    print("\n" + "="*60)
    print("【分析2】Alpha Generator操作后的效果")
    print("="*60)
    
    # 测试ts_diff的效果
    print("\nts_diff(jqd)后的IC:")
    jqd_series = pdf['jqd'].dropna()
    jqd_diff = ts_diff(jqd_series)
    
    common_idx_diff = jqd_diff.index.intersection(ret.index)
    jqd_diff_aligned = jqd_diff.loc[common_idx_diff]
    ret_diff = ret.loc[common_idx_diff]
    
    ic_diff = jqd_diff_aligned.groupby(level=0).corr(ret_diff)
    print(f"  diff后IC均值: {ic_diff.mean():+.4f}")
    print(f"  diff后IC std: {ic_diff.std():.4f}")
    
    # 测试soft_cross的效果
    print("\nsoft_cross(jqd)后的IC:")
    jqd_sc = soft_cross(jqd_series)
    jqd_sc_aligned = jqd_sc.loc[common_idx]
    ic_sc = jqd_sc_aligned.groupby(level=0).corr(ret_aligned)
    print(f"  soft_cross后IC均值: {ic_sc.mean():+.4f}")
    print(f"  soft_cross后IC std: {ic_sc.std():.4f}")
    
    print("\n" + "="*60)
    print("【分析3】组合效果（模拟Alpha Generator）")
    print("="*60)
    
    # 模拟组合：jqd * zd
    print("\n组合: jqd * zd")
    zd_series = pdf['zd'].dropna()
    zd_aligned = zd_series.loc[common_idx]
    
    combo = jqd_aligned * zd_aligned
    ic_combo = combo.groupby(level=0).corr(ret_aligned)
    print(f"  组合IC均值: {ic_combo.mean():+.4f}")
    print(f"  组合IC std: {ic_combo.std():.4f}")
    
    # 结论
    print("\n" + "="*60)
    print("【结论】")
    print("="*60)
    
    if abs(ic_combo.mean()) > 0.1:
        print("\n❌ 发现问题：组合后IC异常高！")
        print("   原因：jqd和zd本身IC就异常")
        print("   建议：需要剔除异常因子")
    
    # 检查是否是正交化问题
    print("\n【正交化检查】")
    print("如果两个因子高度相关，组合后可能产生虚假的高IC")
    
    corr_jqd_zd = jqd_aligned.corr(zd_aligned)
    print(f"corr(jqd, zd) = {corr_jqd_zd:.4f}")
    
    if abs(corr_jqd_zd) > 0.8:
        print("⚠️  两个因子高度相关，组合可能产生虚假信号")
    else:
        print("✅ 因子相关性正常")

if __name__ == '__main__':
    deep_analysis()
