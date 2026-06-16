#!/usr/bin/env python3
"""
正确的Walk-Forward Alpha工厂流程 - 100% Polars版本
流程：先训练Alpha（3年），再验证（测试1年）
"""

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import numpy as np
import polars as pl
from utils.config import load_config
from trainer.loader import Loader
from trainer.ic_engine import ICEngine
from alpha.alpha_generator import AlphaGenerator
from alpha.alpha_combiner import combine_multi


def calculate_ic_stats(df, alpha_col='alpha', ret_col='future_return'):
    """
    直接计算IC统计信息，避免NaN问题
    """
    # 计算每日IC
    daily_ic = df.group_by('date').agg(
        pl.corr(alpha_col, ret_col).alias('ic')
    ).sort('date')

    # 过滤掉NaN
    daily_ic = daily_ic.filter(pl.col('ic').is_not_nan())

    if len(daily_ic) < 20:
        return None

    ic_mean = daily_ic['ic'].mean()
    ic_std = daily_ic['ic'].std()
    ir = ic_mean / (ic_std + 1e-8)
    pos_rate = (daily_ic['ic'] > 0).mean()

    # Regime分析
    n = len(daily_ic)
    ic_series = daily_ic['ic'].to_list()
    split_1 = np.mean(ic_series[:n//3])
    split_2 = np.mean(ic_series[n//3:2*n//3])
    split_3 = np.mean(ic_series[2*n//3:])

    pass_test = ic_mean > 0.002 and min(split_1, split_2, split_3) > -0.05

    return {
        'ic': ic_mean,
        'ir': ir,
        'pos': pos_rate,
        'regime': [split_1, split_2, split_3],
        'pass': pass_test,
        'daily_ic': daily_ic
    }


class WFAlphaPolars:
    """Walk-Forward Alpha工厂 - 100% Polars版本"""

    def __init__(self):
        self.config = load_config('/home/falltree/zt-lab/config/config.yaml')
        self.loader = Loader(self.config)
        self.ic_engine = ICEngine(self.config)
        self.holding_period = self.config['trainer'].get('holding_period', 20)

    def get_factor_list(self):
        """获取因子列表"""
        sample_df = self.loader._load_single_period('daily', years=[2025])
        if sample_df is None:
            return None
        factor_list = self.ic_engine._get_factor_columns(sample_df)
        return factor_list[:30]

    def run_single_year(self, train_years, test_year):
        """对单一年运行完整的训练-验证流程 - 100% Polars版本"""
        print(f"\n{'='*80}")
        print(f"【{test_year}年验证】训练: {train_years} → 测试: {test_year}")
        print(f"{'='*80}")

        # Step 1: 加载训练数据
        print(f"\n[Step 1] 加载训练数据: {train_years}")
        train_df = self.loader._load_single_period('daily', years=train_years)
        if train_df is None or len(train_df) == 0:
            print(f"训练数据加载失败")
            return None

        train_df = train_df.with_columns([
            (pl.col('close').shift(-self.holding_period) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
        ])
        print(f"训练样本数: {len(train_df):,}")

        # Step 2: 获取因子并准备数据
        factor_list = self.get_factor_list()
        print(f"\n[Step 2] 数据准备...")
        print(f"使用因子数: {len(factor_list)}")

        keep_cols = ['date', 'symbol_index', 'future_return'] + [c for c in factor_list if c in train_df.columns]
        train_df = train_df.select(keep_cols)

        # Step 3: 生成Alpha候选 (Polars版本)
        print(f"\n[Step 3] 生成Alpha候选...")
        alpha_gen = AlphaGenerator()
        candidates = alpha_gen.generate_multi(train_df, None, n_candidates=40, cross_ratio=0.2)
        print(f"生成Alpha候选: {len(candidates)}")

        if len(candidates) == 0:
            print("Alpha候选生成失败")
            return None

        # Step 4: 直接计算IC并选择Alpha
        print(f"\n[Step 4] Alpha选择...")
        selected = []
        for i, alpha_series in enumerate(candidates):
            try:
                if i % 10 == 0:
                    print(f"   进度: {i}/{len(candidates)}")

                # 将alpha添加到train_df
                test_df = train_df.with_columns([
                    alpha_series.alias('alpha')
                ]).drop_nulls()

                if len(test_df) < 1000:
                    continue

                stats = calculate_ic_stats(test_df)
                if stats and stats['pass'] and stats['ic'] > 0.003 and stats['ir'] > 0.05:
                    selected.append({
                        'alpha': alpha_series,
                        'ic': stats['ic'],
                        'ir': stats['ir']
                    })
            except Exception as e:
                continue

        print(f"选择通过: {len(selected)}")

        if len(selected) == 0:
            print("无Alpha被选中")
            return None

        # 按IR排序选择最多10个
        selected.sort(key=lambda x: x['ir'], reverse=True)
        wf_selected = [s['alpha'] for s in selected[:10]]
        print(f"WalkForward选择: {len(wf_selected)}")

        # Step 5: 组合Alpha (Polars版本)
        print(f"\n[Step 5] 组合Alpha...")
        final_alpha = combine_multi(wf_selected, train_df, method='ic')
        print(f"Alpha组合完成")

        # Step 6: 在测试数据上验证
        print(f"\n[Step 6] 在{test_year}年验证...")
        test_df = self.loader._load_single_period('daily', years=[test_year])
        if test_df is None or len(test_df) == 0:
            print(f"测试数据加载失败")
            return None

        test_df = test_df.with_columns([
            (pl.col('close').shift(-self.holding_period) / pl.col('close') - 1.0)
            .over('symbol_index')
            .alias('future_return')
        ])
        print(f"测试样本数: {len(test_df):,}")

        keep_test_cols = ['date', 'symbol_index', 'future_return'] + [c for c in factor_list if c in test_df.columns]
        test_df = test_df.select(keep_test_cols)

        # 计算最终Alpha在测试期的IC (Polars版本)
        test_df = test_df.with_columns([
            final_alpha.alias('alpha')
        ])

        daily_ic = test_df.group_by('date').agg(
            pl.corr('alpha', 'future_return').alias('ic')
        ).sort('date')

        # 过滤NaN
        daily_ic = daily_ic.filter(pl.col('ic').is_not_nan())

        if len(daily_ic) == 0:
            print("IC时间序列为空")
            return None

        # 按月汇总 (Polars版本)
        daily_ic = daily_ic.with_columns([
            pl.col('date').str.slice(0, 7).alias('year_month')
        ])

        monthly_ic = daily_ic.group_by('year_month').agg([
            pl.col('ic').mean().alias('ic_mean'),
            pl.col('ic').std().alias('ic_std'),
            pl.col('ic').count().alias('n_days'),
            ((pl.col('ic') > 0).mean() * 100).alias('ic_positive_rate')
        ]).sort('year_month')

        # IC衰减分析 (Polars版本) - 使用滞后相关性
        decay_lags = [1, 3, 5, 10, 20]
        ic_decay = {}

        for lag in decay_lags:
            if len(daily_ic) > lag:
                daily_ic_sorted = daily_ic.sort('date')
                ic_values = daily_ic_sorted['ic'].to_list()

                ic_current = np.array(ic_values[lag:])
                ic_lagged = np.array(ic_values[:-lag])

                if len(ic_current) > 10 and len(ic_lagged) > 10:
                    corr = np.corrcoef(ic_lagged, ic_current)[0, 1]
                    if not np.isnan(corr):
                        ic_decay[f'IC(t+{lag})'] = corr

        # 计算统计指标
        mean_ic = daily_ic['ic'].mean()
        std_ic = daily_ic['ic'].std()
        ir = mean_ic / std_ic if std_ic > 0 else 0
        pos_rate = (daily_ic['ic'] > 0).mean()

        result = {
            'test_year': test_year,
            'train_years': train_years,
            'mean_ic': mean_ic,
            'std_ic': std_ic,
            'ir': ir,
            'pos_rate': pos_rate,
            'n_days': len(daily_ic),
            'monthly_ic': monthly_ic,
            'ic_decay': ic_decay,
            'daily_ic': daily_ic
        }

        self._print_year_result(result)
        return result

    def _print_year_result(self, result):
        """打印年度结果"""
        monthly = result['monthly_ic']

        print(f"\n{'='*60}")
        print(f"【{result['test_year']}年 IC时间序列分析】")
        print(f"{'='*60}")

        print(f"\n1️⃣ IC时间序列分析")
        print(f"   {'指标':<15} {'值':>10} {'评估':<20}")
        print(f"   {'-'*45}")
        print(f"   {'平均IC':<15} {result['mean_ic']:>+10.4f} ", end="")
        if abs(result['mean_ic']) > 0.05:
            print("✅ 很高（接近顶级）")
        elif abs(result['mean_ic']) > 0.02:
            print("✅ 正常")
        else:
            print("⚠️ 偏低")

        print(f"   {'IC标准差':<15} {result['std_ic']:>10.4f} ", end="")
        if result['std_ic'] < 0.03:
            print("✅ 合理")
        elif result['std_ic'] < 0.05:
            print("⚠️ 偏高")
        else:
            print("❌ 过高")

        print(f"   {'IR':<15} {result['ir']:>10.4f} ", end="")
        if result['ir'] > 0.8:
            print("✅ 优秀")
        elif result['ir'] > 0.5:
            print("✅ 正常")
        else:
            print("⚠️ 偏低")

        print(f"   {'正IC率':<15} {result['pos_rate']:>9.1%} ", end="")
        if result['pos_rate'] > 0.8:
            print("⚠️ 偏高（需要警惕）")
        elif result['pos_rate'] > 0.5:
            print("✅ 正常")
        else:
            print("❌ 偏低")

        print(f"\n2️⃣ 月度IC详情（关键发现！）")
        print(f"   {'月份':<10} {'IC值':>10} {'正率':>10} {'评估':<15}")
        print(f"   {'-'*50}")

        for row in monthly.iter_rows(named=True):
            ic_v = row['ic_mean']
            pos_v = row['ic_positive_rate'] / 100.0
            if ic_v > 0.08:
                eval_str = "✅ 很好"
            elif ic_v > 0.03:
                eval_str = "✅ 正常"
            elif ic_v > 0:
                eval_str = "⚠️ 偏低"
            else:
                eval_str = "❌ 负IC！"
            print(f"   {row['year_month']:<10} {ic_v:>+10.4f} {pos_v:>9.1%} {eval_str:<15}")

        if result['ic_decay']:
            print(f"\n3️⃣ IC衰减分析")
            print(f"   {'滞后':<10} {'IC值':>10}")
            print(f"   {'-'*25}")
            for lag_name, lag_val in result['ic_decay'].items():
                print(f"   {lag_name:<10} {lag_val:>+10.4f}")

    def run_full_walkforward(self):
        """运行完整的Walk-Forward验证"""
        print("="*80)
        print("Walk-Forward Alpha工厂验证 (100% Polars版)")
        print("方案: 训练3年 → 测试1年（滚动窗口）")
        print("="*80)

        wf_configs = [
            {'train_years': [2019, 2020, 2021], 'test_year': 2022},
            {'train_years': [2020, 2021, 2022], 'test_year': 2023},
            {'train_years': [2021, 2022, 2023], 'test_year': 2024},
            {'train_years': [2022, 2023, 2024], 'test_year': 2025},
            {'train_years': [2023, 2024, 2025], 'test_year': 2026},
        ]

        all_results = []

        for config in wf_configs:
            result = self.run_single_year(config['train_years'], config['test_year'])
            if result:
                all_results.append({
                    'test_year': result['test_year'],
                    'train_years': config['train_years'],
                    'mean_ic': result['mean_ic'],
                    'std_ic': result['std_ic'],
                    'ir': result['ir'],
                    'pos_rate': result['pos_rate']
                })

        self._print_summary(all_results)
        return all_results

    def _print_summary(self, all_results):
        """打印汇总结果"""
        print("\n" + "="*80)
        print("【Walk-Forward 汇总报告】")
        print("="*80)

        print(f"\n{'测试年份':<10} {'训练期':<15} {'IC均值':>10} {'IR':>10} {'正率':>10}")
        print("-" * 60)
        for r in all_results:
            label = f"{r['train_years'][0]}-{r['train_years'][-1]}"
            print(f"{r['test_year']:<10} {label:<15} {r['mean_ic']:>+10.4f} {r['ir']:>+10.4f} {r['pos_rate']:>9.1%}")

        if len(all_results) > 0:
            wf_ic_mean = np.mean([r['mean_ic'] for r in all_results])
            wf_ic_std = np.std([r['mean_ic'] for r in all_results])
            wf_pos_rate = np.mean([1 if r['mean_ic'] > 0 else 0 for r in all_results])

            print("-" * 60)
            print(f"\n【核心指标】")
            print(f"WF_IC_mean:       {wf_ic_mean:+.4f}")
            print(f"WF_IC_std:        {wf_ic_std:.4f}")
            print(f"WF_positive_rate: {wf_pos_rate:.1%}")


if __name__ == '__main__':
    wf_alpha = WFAlphaPolars()
    results = wf_alpha.run_full_walkforward()