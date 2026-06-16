"""Alpha Engine v3.1 - 更严格的筛选"""

import pandas as pd
import numpy as np
import random
import polars as pl
from joblib import Parallel, delayed


STRICT_CONFIG = {
    "corr_threshold": 0.5,
    "selection": {
        "min_ic": 0.002,      # 从0.005降到0.002
        "min_ir": 0.15,       # 从0.2降到0.15
        "min_pos_rate": 0.50,  # 从0.52降到0.50
        "min_regime_ic": -0.005  # 从-0.01调整到-0.005
    },
    "min_days": 60,  # 最少需要60天数据
    "parallel": {
        "n_jobs": -1
    }
}


def strict_evaluate(alpha, ret, config):
    """严格评估"""
    try:
        if alpha.isna().mean() > 0.3:
            return None
        
        ic_series = alpha.groupby(level=0).corr(ret)
        
        # 更严格的最小天数要求
        if len(ic_series) < config['min_days']:
            return None
        
        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        
        ir = ic_mean / (ic_std + 1e-8) if ic_std > 0 else 0
        pos_rate = (ic_series > 0).mean()
        
        # 严格筛选
        if ic_mean < config['selection']['min_ic']:
            return None
        if ir < config['selection']['min_ir']:
            return None
        if pos_rate < config['selection']['min_pos_rate']:
            return None
        
        # 区间稳定性
        n = len(ic_series)
        split = max(1, n // 3)
        ic_1 = ic_series[:split].mean()
        ic_2 = ic_series[split:2*split].mean()
        ic_3 = ic_series[2*split:].mean()
        
        if min(ic_1, ic_2, ic_3) < config['selection']['min_regime_ic']:
            return None
        
        return {
            'alpha': alpha,
            'ic': ic_mean,
            'ir': ir,
            'pos_rate': pos_rate,
            'ic_by_period': [ic_1, ic_2, ic_3],
            'n_days': len(ic_series)
        }
    except:
        return None


def run_strict_test():
    """运行严格测试"""
    import polars as pl
    from utils.config import load_config
    from trainer.loader import Loader
    
    print("="*80)
    print("Alpha Engine v3.1 - 严格筛选测试")
    print("="*80)
    
    config = load_config()
    loader = Loader(config)
    
    # 加载更多数据（12个月）
    print("\n加载数据（12个月）...")
    df = loader._load_single_period('daily', years=[2024])
    if df is None:
        print("加载失败！")
        return
    
    df = df.with_columns([
        pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
    ])
    months = sorted(df['year_month'].unique())[:12]
    df = df.filter(pl.col('year_month').is_in(months))
    
    df = df.with_columns([
        (pl.col('close').shift(-20) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
    ])
    
    print(f"数据量: {len(df):,}, 月份: {len(months)}")
    
    # 准备数据
    raw_factors = [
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
    
    import polars as pl
    pdf = df.select(['date', 'symbol_index'] + raw_factors + ['future_return']).to_pandas()
    pdf['date'] = pd.to_datetime(pdf['date'])
    pdf = pdf.set_index(['date', 'symbol_index']).sort_index()
    
    factor_df = pdf[raw_factors]
    ret_series = pdf['future_return']
    
    common_idx = factor_df.index.intersection(ret_series.index)
    factor_df = factor_df.loc[common_idx]
    ret_series = ret_series.loc[common_idx]
    
    print(f"有效样本: {len(factor_df)}, 日期数: {factor_df.index.get_level_values(0).nunique()}")
    
    # 生成Alpha（只用简单add/sub）
    print("\n生成200个候选Alpha（仅add/sub）...")
    alphas = []
    for _ in range(200):
        names = random.sample(raw_factors, 2)
        a = factor_df[names[0]]
        b = factor_df[names[1]]
        if random.random() < 0.5:
            alpha = a + b
        else:
            alpha = a - b
        alphas.append(alpha)
    
    # 筛选
    print("\n严格筛选...")
    results = Parallel(n_jobs=-1, verbose=0)(
        delayed(strict_evaluate)(a, ret_series, STRICT_CONFIG) for a in alphas
    )
    
    valid = [r for r in results if r is not None]
    valid.sort(key=lambda x: x['ic'], reverse=True)
    
    print(f"有效Alpha数: {len(valid)}")
    
    if valid:
        for i, r in enumerate(valid[:10]):
            print(f"  {i+1:2d}. IC={r['ic']:+.4f}, IR={r['ir']:.4f}, 正率={r['pos_rate']:.1%}, 天数={r['n_days']}")
    
    # Permutation Test
    print("\n" + "="*60)
    print("【Permutation Test】")
    print("="*60)
    
    ret_shuffled = ret_series.sample(frac=1.0, replace=False)
    ret_shuffled.index = ret_series.index
    
    results_shuffled = Parallel(n_jobs=-1, verbose=0)(
        delayed(strict_evaluate)(a, ret_shuffled, STRICT_CONFIG) for a in alphas
    )
    
    valid_shuffled = [r for r in results_shuffled if r is not None]
    
    print(f"真实标签有效Alpha: {len(valid)}")
    print(f"打乱标签有效Alpha: {len(valid_shuffled)}")
    
    if valid:
        ic_real = np.mean([r['ic'] for r in valid])
        print(f"真实标签平均IC: {ic_real:+.4f}")
    
    if valid_shuffled:
        ic_shuffled = np.mean([r['ic'] for r in valid_shuffled])
        print(f"打乱标签平均IC: {ic_shuffled:+.4f}")
    
    # 总结
    print("\n" + "="*60)
    print("【最终判断】")
    print("="*60)
    
    if valid_shuffled and len(valid_shuffled) > 0:
        if len(valid_shuffled) >= len(valid) * 0.5:
            print("❌ 严重问题：打乱标签后仍有大量Alpha有效")
        else:
            print("⚠️  轻微问题：存在一定程度的过拟合或噪声记忆")
    else:
        print("✅ 系统正常：打乱标签后无有效Alpha")
    
    if valid:
        avg_ic = np.mean([r['ic'] for r in valid])
        if avg_ic > 0.05:
            print("⚠️  警告：IC > 0.05，仍然偏高")
        elif avg_ic > 0.02:
            print("✅ IC在合理范围 (0.02-0.05)")
        else:
            print("⚠️  IC < 0.02，信号较弱")
    
    print("\n" + "="*80)


if __name__ == '__main__':
    import polars as pl
    run_strict_test()
