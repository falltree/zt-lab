import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import polars as pl
import numpy as np
import yaml

print("=" * 80)
print("🔥 Regime System Comparison Test")
print("=" * 80)
print("Using existing alpha scores for fast comparison")
print("=" * 80)

def load_config():
    with open('config/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    
    # 加载已有的alpha数据
    alpha_path = 'storage/models/output/daily/alpha/alpha_scores_daily_multi_freq_polars.parquet'
    print(f"\nLoading alpha scores from: {alpha_path}")
    
    try:
        alpha_df = pl.read_parquet(alpha_path)
        print(f"Alpha data loaded: {len(alpha_df):,} records")
    except Exception as e:
        print(f"❌ Failed to load alpha data: {e}")
        return
    
    # 加载daily数据
    daily_path = 'storage/cs/daily/year=2025/'
    print(f"\nLoading daily data from: {daily_path}")
    
    try:
        daily_df = pl.read_parquet(daily_path)
        print(f"Daily data loaded: {len(daily_df):,} records")
    except Exception as e:
        print(f"❌ Failed to load daily data: {e}")
        return
    
    # 统一日期类型
    alpha_df = alpha_df.with_columns(pl.col('date').cast(pl.Date))
    daily_df = daily_df.with_columns(pl.col('date').cast(pl.Date))
    
    # 计算future_return
    daily_df = daily_df.with_columns([
        (pl.col('close').shift(-20) / pl.col('close') - 1.0)
        .over('symbol_index')
        .alias('future_return')
    ])
    
    # 合并数据
    combined_df = alpha_df.join(
        daily_df.select(['date', 'symbol_index', 'close', 'future_return', 
                        'zl1', 'zl2', 'zl3', 'adx', 'ma5', 'ma10', 'ma20',
                        'lb', 'ub', 'bb', 'rsi1', 'rsi2', 'rsi3',
                        'band_width', 'vol', 'mavol35']),
        on=['date', 'symbol_index'],
        how='left'
    ).drop_nulls()
    
    print(f"\nCombined data: {len(combined_df):,} records")
    
    # === 无Regime版本 (使用原始alpha_score) ===
    print("\n" + "="*60)
    print("📈 无Regime版本")
    print("="*60)
    
    # 按月IC
    baseline_monthly_ic = (
        combined_df
        .with_columns(pl.col('date').dt.strftime('%Y-%m').alias('month'))
        .group_by('month')
        .agg(pl.corr('alpha_score', 'future_return').alias('ic'))
        .sort('month')
    )
    
    print("\n月度IC:")
    for row in baseline_monthly_ic.iter_rows(named=True):
        print(f"  {row['month']}: IC={row['ic']:.4f}")
    
    # 整体统计
    baseline_ic_mean = baseline_monthly_ic['ic'].mean()
    baseline_ic_std = baseline_monthly_ic['ic'].std()
    baseline_ir = baseline_ic_mean / (baseline_ic_std + 1e-8)
    
    print(f"\n统计摘要:")
    print(f"  平均IC: {baseline_ic_mean:.4f}")
    print(f"  IC标准差: {baseline_ic_std:.4f}")
    print(f"  IR: {baseline_ir:.4f}")
    
    # TopN策略
    baseline_topn = (
        combined_df
        .with_columns([
            pl.col('alpha_score').rank('dense', descending=True).over('date').alias('rank')
        ])
        .filter(pl.col('rank') <= 20)
        .group_by('date')
        .agg(pl.col('future_return').mean().alias('daily_ret'))
        .sort('date')
    )
    
    baseline_return = (1 + baseline_topn['daily_ret']).product() - 1
    baseline_sharpe = (baseline_topn['daily_ret'].mean() / (baseline_topn['daily_ret'].std() + 1e-8)) * np.sqrt(252)
    
    print(f"\nTopN策略:")
    print(f"  累计收益: {baseline_return:.2%}")
    print(f"  夏普率: {baseline_sharpe:.2f}")
    
    # === 有Regime版本 ===
    print("\n" + "="*60)
    print("🚀 有Regime版本")
    print("="*60)
    
    from trainer.regime_engine import RegimeEngine
    from trainer.dynamic_weight_engine import DynamicWeightEngine
    from trainer.signal_enhancer import SignalEnhancer
    
    # Regime Engine
    print("\nRunning Regime Engine...")
    regime_engine = RegimeEngine()
    df_for_regime = combined_df.rename({'future_return': 'label'})
    regime_df = regime_engine.compute_regime(df_for_regime)
    
    print(f"Regime分布:")
    for row in regime_df['regime'].value_counts().iter_rows(named=True):
        print(f"  {row['regime']}: {row['count']} days")
    
    # Dynamic Weight Engine
    print("\nRunning Dynamic Weight Engine...")
    factor_groups = {
        "trend": ["zl1", "zl2", "zl3", "adx", "ma5", "ma10", "ma20"],
        "mean_revert": ["lb", "ub", "bb", "rsi1", "rsi2", "rsi3"],
        "vol": ["band_width", "vol", "mavol35"]
    }
    
    dyn_engine = DynamicWeightEngine(factor_groups)
    df_dyn = dyn_engine.apply(combined_df, regime_df)
    print(f"动态权重列生成: {len([c for c in df_dyn.columns if c.endswith('_w')])} 列")
    
    # Signal Enhancer
    print("\nRunning Signal Enhancer...")
    enhancer = SignalEnhancer()
    df_enhanced = enhancer.enhance(df_dyn)
    
    # 按月IC (使用alpha_dyn)
    regime_monthly_ic = (
        df_enhanced
        .with_columns(pl.col('date').dt.strftime('%Y-%m').alias('month'))
        .group_by('month')
        .agg(pl.corr('alpha_dyn', 'future_return').alias('ic'))
        .sort('month')
    )
    
    print("\n月度IC:")
    for row in regime_monthly_ic.iter_rows(named=True):
        print(f"  {row['month']}: IC={row['ic']:.4f}")
    
    # 整体统计
    regime_ic_mean = regime_monthly_ic['ic'].mean()
    regime_ic_std = regime_monthly_ic['ic'].std()
    regime_ir = regime_ic_mean / (regime_ic_std + 1e-8)
    
    print(f"\n统计摘要:")
    print(f"  平均IC: {regime_ic_mean:.4f}")
    print(f"  IC标准差: {regime_ic_std:.4f}")
    print(f"  IR: {regime_ir:.4f}")
    
    # TopN策略
    regime_topn = (
        df_enhanced
        .with_columns([
            pl.col('alpha_dyn').rank('dense', descending=True).over('date').alias('rank')
        ])
        .filter(pl.col('rank') <= 20)
        .group_by('date')
        .agg(pl.col('future_return').mean().alias('daily_ret'))
        .sort('date')
    )
    
    regime_return = (1 + regime_topn['daily_ret']).product() - 1
    regime_sharpe = (regime_topn['daily_ret'].mean() / (regime_topn['daily_ret'].std() + 1e-8)) * np.sqrt(252)
    
    print(f"\nTopN策略:")
    print(f"  累计收益: {regime_return:.2%}")
    print(f"  夏普率: {regime_sharpe:.2f}")
    
    # === 对比总结 ===
    print("\n" + "="*80)
    print("📊 无Regime vs 有Regime 对比")
    print("="*80)
    
    print(f"""
{'指标':<15} {'无Regime':<15} {'有Regime':<15} {'变化':<10}
{'-'*55}
{'平均IC':<15} {baseline_ic_mean:<15.4f} {regime_ic_mean:<15.4f} {((regime_ic_mean - baseline_ic_mean)/abs(baseline_ic_mean+1e-8)*100):>8.1f}%
{'IC标准差':<15} {baseline_ic_std:<15.4f} {regime_ic_std:<15.4f} {((regime_ic_std - baseline_ic_std)/abs(baseline_ic_std+1e-8)*100):>8.1f}%
{'IR':<15} {baseline_ir:<15.4f} {regime_ir:<15.4f} {((regime_ir - baseline_ir)/abs(baseline_ir+1e-8)*100):>8.1f}%
{'TopN收益':<15} {baseline_return:<15.2%} {regime_return:<15.2%} {((regime_return - baseline_return)/abs(baseline_return+1e-8)*100):>8.1f}%
{'夏普率':<15} {baseline_sharpe:<15.2f} {regime_sharpe:<15.2f} {((regime_sharpe - baseline_sharpe)/abs(baseline_sharpe+1e-8)*100):>8.1f}%
""")
    
    print("\n" + "="*80)
    print("✅ Regime对比测试完成！")
    print("="*80)

if __name__ == "__main__":
    main()
