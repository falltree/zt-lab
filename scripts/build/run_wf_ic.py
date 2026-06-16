#!/usr/bin/env python3
"""
Walk-Forward IC分析脚本
按用户要求输出详细的年度WF_IC和月度IC时间序列
"""

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import pandas as pd
import polars as pl
from utils.config import load_config
from trainer.loader import Loader
from trainer.ic_engine import ICEngine
from trainer.ic_engine_v2 import ICEngineV2


def run_wf_ic_analysis():
    """执行Walk-Forward IC分析"""
    config = load_config('/home/falltree/zt-lab/config/config.yaml')
    loader = Loader(config)
    ic_engine = ICEngine(config)
    holding_period = config['trainer'].get('holding_period', 20)
    
    wf_configs = [
        {'train_years': [2019, 2020, 2021], 'test_year': 2022},
        {'train_years': [2020, 2021, 2022], 'test_year': 2023},
        {'train_years': [2021, 2022, 2023], 'test_year': 2024},
        {'train_years': [2022, 2023, 2024], 'test_year': 2025},
        {'train_years': [2023, 2024, 2025], 'test_year': 2026},
    ]
    
    sample_df = loader._load_single_period('daily', years=[2025])
    factor_list = ic_engine._get_factor_columns(sample_df)
    factor_list = factor_list[:30]
    
    all_wf_results = {}
    yearly_ic_series = {}
    
    for config_item in wf_configs:
        train_years = config_item['train_years']
        test_year = config_item['test_year']
        
        print(f"\n{'='*60}")
        print(f"滚动窗口: 训练 {train_years} → 测试 {test_year}")
        print(f"{'='*60}")
        
        train_df = loader._load_single_period('daily', years=train_years)
        test_df = loader._load_single_period('daily', years=[test_year])
        
        if train_df is None or test_df is None:
            print(f"数据加载失败，跳过")
            continue
        
        train_df = train_df.sort(['symbol_index', 'date'])
        test_df = test_df.sort(['symbol_index', 'date'])
        
        train_df = train_df.with_columns([
            (pl.col('close').shift(-holding_period) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
        ])
        test_df = test_df.with_columns([
            (pl.col('close').shift(-holding_period) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
        ])
        
        print(f"训练样本: {len(train_df):,}, 测试样本: {len(test_df):,}")
        
        train_ic_results = ic_engine.calculate_ic(train_df, factor_list=factor_list, parallel=False)
        train_ic_df = ic_engine.get_ic_summary(train_ic_results)
        train_ic_mean = train_ic_df['spearman_ic'].mean() if not train_ic_df.empty else 0.0
        
        test_ic_results = ic_engine.calculate_ic(test_df, factor_list=factor_list, parallel=False)
        test_ic_df = ic_engine.get_ic_summary(test_ic_results)
        
        if test_ic_df.empty:
            print("IC计算失败，跳过")
            continue
        
        test_ic_mean = test_ic_df['spearman_ic'].mean()
        test_ic_std = test_ic_df['spearman_ic'].std()
        test_ic_positive_rate = (test_ic_df['spearman_ic'] > 0).mean()
        
        print(f"训练期IC均值: {train_ic_mean:+.4f}")
        print(f"测试期IC均值: {test_ic_mean:+.4f}, IC标准差: {test_ic_std:.4f}, 正率: {test_ic_positive_rate:.1%}")
        
        test_ic_by_date = ic_engine.calculate_ic_by_date(test_df, factor_list=factor_list)
        
        ic_records = []
        dates = sorted(test_ic_by_date.keys())
        for date in dates:
            daily_ic = test_ic_by_date[date]
            for factor, ic_val in daily_ic.items():
                ic_records.append({'date': date, 'factor': factor, 'ic': ic_val})
        
        test_ic_ts = pd.DataFrame(ic_records)
        
        test_ic_ts['date'] = pd.to_datetime(test_ic_ts['date'])
        test_ic_ts['year_month'] = test_ic_ts['date'].dt.strftime('%Y-%m')
        
        monthly_ic = test_ic_ts.groupby('year_month').agg({
            'ic': ['mean', 'std', 'count']
        }).reset_index()
        monthly_ic.columns = ['year_month', 'ic_mean', 'ic_std', 'n_records']
        monthly_ic['ic_positive_rate'] = test_ic_ts.groupby('year_month').apply(
            lambda x: (x['ic'] > 0).mean()
        ).values
        monthly_ic = monthly_ic.sort_values('year_month')
        
        daily_ic_series = test_ic_ts.groupby('date')['ic'].mean().sort_index()
        decay_lags = [1, 3, 5, 10, 20]
        ic_decay = {}
        for lag in decay_lags:
            if len(daily_ic_series) > lag:
                ic_lagged = daily_ic_series.iloc[:-lag].values
                ic_current = daily_ic_series.iloc[lag:].values
                if len(ic_lagged) > 10 and len(ic_current) > 10:
                    corr = np.corrcoef(ic_lagged, ic_current)[0, 1]
                    ic_decay[f'IC(t+{lag})'] = corr
        
        yearly_ic_series[test_year] = {
            'monthly': monthly_ic,
            'decay': ic_decay
        }
        
        all_wf_results[test_year] = {
            'train_period': f"{train_years[0]}-{train_years[-1]}",
            'train_years': train_years,
            'train_ic_mean': train_ic_mean,
            'test_ic_mean': test_ic_mean,
            'test_ic_std': test_ic_std,
            'test_ic_positive_rate': test_ic_positive_rate,
        }
        
        del train_df
        del test_df
    
    wf_ic_mean = np.mean([r['test_ic_mean'] for r in all_wf_results.values()])
    wf_ic_std = np.std([r['test_ic_mean'] for r in all_wf_results.values()])
    wf_positive_rate = np.mean([1 if r['test_ic_mean'] > 0 else 0 for r in all_wf_results.values()])
    
    print("\n" + "=" * 80)
    print("【Walk-Forward IC 分析报告】")
    print("=" * 80)
    
    print("\n" + "=" * 80)
    print("【核心指标汇总 - 跨年份】")
    print("=" * 80)
    print(f"WF_IC_mean:       {wf_ic_mean:+.4f}")
    print(f"WF_IC_std:       {wf_ic_std:.4f}")
    print(f"WF_positive_rate: {wf_positive_rate:.1%}")
    
    print("\n" + "=" * 80)
    print("【各年份详细结果】")
    print("=" * 80)
    print(f"{'测试年份':<10} {'训练期':<15} {'WF_IC':>10} {'IC_std':>10} {'正率':>10}")
    print("-" * 60)
    for year, data in sorted(all_wf_results.items()):
        print(f"{year:<10} {data['train_period']:<15} {data['test_ic_mean']:>+10.4f} {data['test_ic_std']:>10.4f} {data['test_ic_positive_rate']:>9.1%}")
    
    for year in sorted(yearly_ic_series.keys()):
        ic_data = yearly_ic_series[year]
        monthly = ic_data['monthly']
        decay = ic_data['decay']
        
        print("\n" + "=" * 80)
        print(f"【{year}年 IC时间序列分析】")
        print("=" * 80)
        
        if not monthly.empty:
            mean_ic = monthly['ic_mean'].mean()
            std_ic = monthly['ic_mean'].std()
            ir = mean_ic / std_ic if std_ic > 0 else 0
            pos_rate = (monthly['ic_mean'] > 0).mean()
            
            print(f"\n1️⃣ IC时间序列分析")
            print(f"   {'指标':<15} {'值':>10} {'评估':<20}")
            print(f"   {'-'*45}")
            print(f"   {'平均IC':<15} {mean_ic:>+10.4f} ", end="")
            if abs(mean_ic) > 0.05:
                print("✅ 很高（接近顶级）")
            elif abs(mean_ic) > 0.02:
                print("✅ 正常")
            else:
                print("⚠️ 偏低")
                
            print(f"   {'IC标准差':<15} {std_ic:>10.4f} ", end="")
            if std_ic < 0.03:
                print("✅ 合理")
            elif std_ic < 0.05:
                print("⚠️ 偏高")
            else:
                print("❌ 过高")
                
            print(f"   {'IR':<15} {ir:>10.4f} ", end="")
            if ir > 0.8:
                print("✅ 优秀")
            elif ir > 0.5:
                print("✅ 正常")
            else:
                print("⚠️ 偏低")
                
            print(f"   {'正IC率':<15} {pos_rate:>9.1%} ", end="")
            if pos_rate > 0.8:
                print("⚠️ 偏高（需要警惕）")
            elif pos_rate > 0.5:
                print("✅ 正常")
            else:
                print("❌ 偏低")
            
            print(f"\n2️⃣ 月度IC详情（关键发现！）")
            print(f"   {'月份':<10} {'IC值':>10} {'正率':>10} {'评估':<15}")
            print(f"   {'-'*50}")
            for _, row in monthly.iterrows():
                ic_v = row['ic_mean']
                pos_v = row['ic_positive_rate']
                eval_str = ""
                if ic_v > 0.08:
                    eval_str = "✅ 很好"
                elif ic_v > 0.03:
                    eval_str = "✅ 正常"
                elif ic_v > 0:
                    eval_str = "⚠️ 偏低"
                else:
                    eval_str = "❌ 负IC！"
                print(f"   {row['year_month']:<10} {ic_v:>+10.4f} {pos_v:>9.1%} {eval_str:<15}")
            
            if decay:
                print(f"\n3️⃣ IC衰减分析")
                print(f"   {'滞后':<10} {'IC值':>10}")
                print(f"   {'-'*25}")
                for lag_name, lag_val in decay.items():
                    print(f"   {lag_name:<10} {lag_val:>+10.4f}")
        print()


if __name__ == '__main__':
    run_wf_ic_analysis()