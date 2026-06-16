"""快速Permutation Test - 验证数据泄露"""

import pandas as pd
import numpy as np
import polars as pl
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
import time

logger = AlphaLogger('quick_permutation')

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

def simple_ic_test():
    """直接测试原始因子的IC，快速判断"""
    print("="*80)
    print("快速IC诊断 - 原始因子")
    print("="*80)
    
    config = load_config()
    loader = Loader(config)
    
    print("\n加载数据...")
    df = loader._load_single_period('daily', years=[2024])
    if df is None:
        print("无法加载数据！")
        return
    
    # 只取前1个月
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
    
    # 直接计算每个原始因子的IC
    raw_factors = get_raw_factors()
    
    print("\n" + "="*60)
    print("【原始因子IC诊断】")
    print("="*60)
    
    results = []
    for factor in raw_factors[:10]:  # 只测前10个因子
        try:
            factor_data = df.select(['date', 'symbol_index', factor, 'future_return']).to_pandas()
            factor_data = factor_data.dropna()
            
            if len(factor_data) < 1000:
                continue
            
            # 计算IC（按日期分组）
            ic_by_date = factor_data.groupby('date').apply(
                lambda x: x[factor].corr(x['future_return'])
            )
            
            ic_mean = ic_by_date.mean()
            ic_std = ic_by_date.std()
            ic_ir = ic_mean / (ic_std + 1e-8)
            ic_pos_rate = (ic_by_date > 0).mean()
            
            results.append({
                'factor': factor,
                'ic': ic_mean,
                'ir': ic_ir,
                'pos_rate': ic_pos_rate
            })
            
            print(f"  {factor:12s}: IC={ic_mean:+.4f}, IR={ic_ir:+.4f}, 正率={ic_pos_rate:.1%}")
        except Exception as e:
            print(f"  {factor:12s}: 错误 - {e}")
    
    if results:
        avg_ic = np.mean([r['ic'] for r in results])
        avg_ir = np.mean([r['ir'] for r in results])
        
        print("\n" + "="*60)
        print(f"【平均】IC={avg_ic:+.4f}, IR={avg_ir:+.4f}")
        print("="*60)
        
        # 判断
        if avg_ic > 0.05:
            print("\n⚠️  IC过高！原始因子就有这么高的IC？")
            print("   可能原因：")
            print("   1. future_return计算有问题")
            print("   2. 数据泄露")
            print("   3. 标签泄露")
        elif avg_ic > 0.02:
            print("\n✅ IC在合理范围 (0.02-0.05)")
        else:
            print("\n⚠️  IC过低 (<0.02)，信号较弱")

if __name__ == '__main__':
    simple_ic_test()
