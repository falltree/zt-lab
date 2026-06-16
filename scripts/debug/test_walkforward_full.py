import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import polars as pl
import numpy as np
from typing import List, Dict, Any
from trainhub import TrainHub
from trainer.regime_engine import RegimeEngine
from trainer.dynamic_weight_engine import DynamicWeightEngine
from trainer.signal_enhancer import SignalEnhancer
from trainer.loader import Loader
from engines.multi_freq_feature_builder import MultiFreqFeatureBuilder
import yaml

print("=" * 80)
print("🔥 Full WalkForward Testing with Regime Comparison")
print("=" * 80)

# === 配置 ===
WINDOWS = [
    {'train': [2019, 2020, 2021], 'test': 2022},
    {'train': [2020, 2021, 2022], 'test': 2023},
    {'train': [2021, 2022, 2023], 'test': 2024},
    {'train': [2022, 2023, 2024], 'test': 2025}
]

FACTOR_GROUPS = {
    "trend": ["zl1", "zl2", "zl3", "adx", "ma5", "ma10", "ma20"],
    "mean_revert": ["lb", "ub", "bb", "rsi1", "rsi2", "rsi3"],
    "vol": ["band_width", "vol", "mavol35"]
}

def load_config():
    with open('config/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def run_single_window(train_years: List[int], test_year: int, config: dict) -> Dict[str, Any]:
    """运行单个WalkForward窗口"""
    print(f"\n{'='*60}")
    print(f"Running Window: Train={train_years} → Test={test_year}")
    print('='*60)
    
    try:
        # 加载数据
        loader = Loader(config, periods=['daily', 'min60'])
        multi_freq_builder = MultiFreqFeatureBuilder(config)
        
        print(f"Loading daily data for {train_years + [test_year]}...")
        daily_train = loader._load_single_period('daily', years=train_years)
        daily_test = loader._load_single_period('daily', years=[test_year])
        
        print(f"Loading min60 data for {train_years + [test_year]}...")
        # min60数据从2022开始
        min60_train_years = [y for y in train_years if y >= 2022]
        min60_test_years = [test_year] if test_year >= 2022 else []
        
        min60_train = loader._load_single_period('min60', years=min60_train_years)
        min60_test = loader._load_single_period('min60', years=min60_test_years)
        
        if daily_train is None or daily_test is None:
            print(f"⚠️  No data available for this window")
            return None
        
        print(f"  Train data: {len(daily_train):,} records")
        print(f"  Test data: {len(daily_test):,} records")
        
        # 特征融合
        print("MultiFreqFeatureBuilder...")
        if min60_train is not None and len(min60_train) > 0:
            daily_train_enhanced = multi_freq_builder.transform(daily_train, min60_train)
        else:
            daily_train_enhanced = daily_train
        
        if min60_test is not None and len(min60_test) > 0:
            daily_test_enhanced = multi_freq_builder.transform(daily_test, min60_test)
        else:
            daily_test_enhanced = daily_test
        
        # 计算future_return
        daily_train_enhanced = daily_train_enhanced.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0).over('symbol_index').alias('future_return')
        ])
        daily_test_enhanced = daily_test_enhanced.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0).over('symbol_index').alias('future_return')
        ])
        
        # === 无Regime版本 ===
        print("Computing baseline IC...")
        baseline_ic = compute_ic_by_month(daily_test_enhanced)
        
        # === 有Regime版本 ===
        print("Applying Regime Engine...")
        regime_engine = RegimeEngine()
        dyn_engine = DynamicWeightEngine(FACTOR_GROUPS)
        enhancer = SignalEnhancer()
        
        # 训练集上学习regime模式
        df_for_regime_train = daily_train_enhanced.rename({'future_return': 'label'})
        train_regime = regime_engine.compute_regime(df_for_regime_train)
        
        # 测试集上应用
        df_for_regime_test = daily_test_enhanced.rename({'future_return': 'label'})
        test_regime = regime_engine.compute_regime(df_for_regime_test)
        
        # 应用动态权重
        df_dyn = dyn_engine.apply(daily_test_enhanced, test_regime)
        df_enhanced = enhancer.enhance(df_dyn)
        
        # 计算有Regime的IC
        regime_ic = compute_ic_by_month(df_enhanced, alpha_col='alpha_dyn')
        
        # 计算TopN策略收益
        baseline_topn = compute_topn_performance(daily_test_enhanced)
        regime_topn = compute_topn_performance(df_enhanced, alpha_col='alpha_dyn')
        
        result = {
            'train_years': train_years,
            'test_year': test_year,
            'baseline_ic': baseline_ic,
            'regime_ic': regime_ic,
            'baseline_topn': baseline_topn,
            'regime_topn': regime_topn,
            'regime_distribution': test_regime['regime'].value_counts().to_dict()
        }
        
        print(f"✅ Window completed: Test Year={test_year}")
        return result
        
    except Exception as e:
        print(f"❌ Error in window {train_years}→{test_year}: {e}")
        import traceback
        traceback.print_exc()
        return None

def compute_ic_by_month(df: pl.DataFrame, alpha_col: str = 'alpha_score') -> Dict[str, float]:
    """按月计算IC"""
    if alpha_col not in df.columns:
        return {}
    
    df = df.with_columns([
        pl.col('date').dt.strftime('%Y-%m').alias('month')
    ])
    
    monthly_ic = (
        df.group_by('month')
        .agg(pl.corr(alpha_col, 'future_return').alias('ic'))
        .sort('month')
    )
    
    return {row['month']: row['ic'] for row in monthly_ic.iter_rows(named=True)}

def compute_topn_performance(df: pl.DataFrame, alpha_col: str = 'alpha_score', top_n: int = 20) -> Dict[str, float]:
    """计算TopN策略表现"""
    if alpha_col not in df.columns:
        return {'return': 0.0, 'sharpe': 0.0}
    
    # 每日选TopN
    daily_topn = (
        df.with_columns([
            pl.col(alpha_col).rank('dense', descending=True).over('date').alias('rank')
        ])
        .filter(pl.col('rank') <= top_n)
    )
    
    # 计算每日平均收益
    daily_return = (
        daily_topn.group_by('date')
        .agg(pl.col('future_return').mean().alias('daily_ret'))
        .sort('date')
    )
    
    if len(daily_return) < 2:
        return {'return': 0.0, 'sharpe': 0.0}
    
    total_return = (1 + daily_return['daily_ret']).product() - 1
    sharpe_ratio = (daily_return['daily_ret'].mean() / (daily_return['daily_ret'].std() + 1e-8)) * np.sqrt(252)
    
    return {
        'return': float(total_return),
        'sharpe': float(sharpe_ratio),
        'days': len(daily_return)
    }

def main():
    config = load_config()
    
    all_results = []
    
    for window in WINDOWS:
        result = run_single_window(window['train'], window['test'], config)
        if result:
            all_results.append(result)
            # 清理内存
            import gc
            gc.collect()
    
    # === 汇总结果 ===
    print("\n" + "="*80)
    print("📊 WalkForward Results Summary")
    print("="*80)
    
    # 打印详细结果
    print("\n" + "-"*60)
    print("详细月度IC对比")
    print("-"*60)
    
    for result in all_results:
        print(f"\n📅 Test Year: {result['test_year']}")
        print(f"   Train Period: {result['train_years']}")
        
        print("\n   📈 无Regime IC:")
        for month, ic in sorted(result['baseline_ic'].items()):
            print(f"     {month}: {ic:.4f}")
        
        print("\n   🚀 有Regime IC:")
        for month, ic in sorted(result['regime_ic'].items()):
            print(f"     {month}: {ic:.4f}")
        
        print(f"\n   📊 TopN策略对比:")
        print(f"     无Regime - Return: {result['baseline_topn']['return']:.2%}, Sharpe: {result['baseline_topn']['sharpe']:.2f}")
        print(f"     有Regime - Return: {result['regime_topn']['return']:.2%}, Sharpe: {result['regime_topn']['sharpe']:.2f}")
        
        print(f"\n   🎯 Regime分布:")
        for regime, count in result['regime_distribution'].items():
            print(f"     {regime}: {count} days")
    
    # 整体汇总
    print("\n" + "-"*60)
    print("整体汇总")
    print("-"*60)
    
    baseline_ics = []
    regime_ics = []
    baseline_returns = []
    regime_returns = []
    
    for result in all_results:
        baseline_ics.extend(list(result['baseline_ic'].values()))
        regime_ics.extend(list(result['regime_ic'].values()))
        baseline_returns.append(result['baseline_topn']['return'])
        regime_returns.append(result['regime_topn']['return'])
    
    print(f"\n📈 无Regime:")
    print(f"   平均IC: {np.mean(baseline_ics):.4f}")
    print(f"   IC标准差: {np.std(baseline_ics):.4f}")
    print(f"   IR: {np.mean(baseline_ics) / (np.std(baseline_ics) + 1e-8):.4f}")
    print(f"   平均TopN收益: {np.mean(baseline_returns):.2%}")
    
    print(f"\n🚀 有Regime:")
    print(f"   平均IC: {np.mean(regime_ics):.4f}")
    print(f"   IC标准差: {np.std(regime_ics):.4f}")
    print(f"   IR: {np.mean(regime_ics) / (np.std(regime_ics) + 1e-8):.4f}")
    print(f"   平均TopN收益: {np.mean(regime_returns):.2%}")
    
    print(f"\n⚡ 改进对比:")
    print(f"   IC提升: {(np.mean(regime_ics) - np.mean(baseline_ics)) / abs(np.mean(baseline_ics) + 1e-8):.1%}")
    print(f"   IR提升: {(np.mean(regime_ics)/np.std(regime_ics) - np.mean(baseline_ics)/np.std(baseline_ics)) / (np.mean(baseline_ics)/np.std(baseline_ics) + 1e-8):.1%}")
    print(f"   TopN收益提升: {(np.mean(regime_returns) - np.mean(baseline_returns)) / abs(np.mean(baseline_returns) + 1e-8):.1%}")
    
    print("\n" + "="*80)
    print("✅ WalkForward测试完成！")
    print("="*80)

if __name__ == "__main__":
    main()
