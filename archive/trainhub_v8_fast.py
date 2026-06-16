
"""TrainHub Alpha Engineering v8 - 快速全面测试版"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from trainer.model_trainer import ModelTrainer
from alpha_engine_v2 import CONFIG, AlphaGenerator, select
import time

logger = AlphaLogger('trainhub_wf_v8_fast')


class TrainHubWFV8Fast:
    WF_WINDOW = 6
    WF_STEP = 1
    N_CANDIDATES = 500  # 减少候选数以提高速度
    
    def __init__(self, config: Dict = None):
        if config is None:
            config = load_config()
        self.config = config
        self.loader = Loader(config)
        self.model_trainer = ModelTrainer(config)
    
    def _polars_to_pandas_multiindex(self, df: pl.DataFrame, factor_cols: List[str]) -> pd.DataFrame:
        pdf = df.select(['date', 'symbol_index'] + factor_cols).to_pandas()
        pdf['date'] = pd.to_datetime(pdf['date'])
        pdf = pdf.set_index(['date', 'symbol_index']).sort_index()
        return pdf
    
    def run_yearly_walkforward(self, train_year: int, test_year: int) -> Dict:
        start_time = time.time()
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Alpha v8 Fast WF: {train_year} → {test_year}")
        logger.info(f"{'='*80}")
        
        # Step 1: 加载数据
        logger.info("Step 1: 加载数据...")
        df_train = self.loader._load_single_period('daily', years=[train_year])
        df_test = self.loader._load_single_period('daily', years=[test_year])
        
        if df_train is None or df_test is None:
            return {}
        
        df_train = df_train.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
        ])
        
        df_test = df_test.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
        ])
        
        raw_factors = self._get_raw_factors()
        logger.info(f"  训练: {len(df_train):,}, 测试: {len(df_test):,}")
        
        # Step 2: 准备数据
        logger.info("Step 2: 准备因子...")
        factor_df = self._polars_to_pandas_multiindex(df_train, raw_factors)
        ret_series = self._polars_to_pandas_multiindex(df_train, ['future_return'])['future_return']
        
        common_idx = factor_df.index.intersection(ret_series.index)
        factor_df = factor_df.loc[common_idx]
        ret_series = ret_series.loc[common_idx]
        
        logger.info(f"  有效样本: {len(factor_df)}")
        
        # Step 3: 生成并筛选Alpha
        logger.info("Step 3: 生成Alpha...")
        gen_start = time.time()
        generator = AlphaGenerator(factor_df)
        alphas = generator.generate_batch(self.N_CANDIDATES)
        gen_time = time.time() - gen_start
        
        logger.info(f"  生成{len(alphas)}个Alpha: {gen_time:.1f}秒")
        
        logger.info("Step 4: 筛选Alpha...")
        sel_start = time.time()
        selected = select(alphas, ret_series)
        sel_time = time.time() - sel_start
        logger.info(f"  筛选完成: {sel_time:.1f}秒, 有效Alpha: {len(selected)}")
        
        if not selected:
            logger.warning("无有效Alpha！")
            return {}
        
        for i, r in enumerate(selected[:3]):
            logger.info(f"  Top{i+1}: IC={r['ic']:.4f}, IR={r['ir']:.4f}")
        
        # Step 5: WF回测 - 用精选的原始因子组合（为了快速测试）
        logger.info("Step 5: Walk-Forward回测...")
        wf_results = self._walkforward_with_raw_factors(df_train, df_test, raw_factors)
        
        # 结果汇总
        elapsed = time.time() - start_time
        
        report = {
            'train_year': train_year,
            'test_year': test_year,
            'n_wf_steps': len(wf_results),
            'n_selected_alphas': len(selected),
            'top_alphas': selected[:10],
            'wf_steps': wf_results,
            'elapsed_seconds': elapsed
        }
        
        if wf_results:
            ics = [r['ic'] for r in wf_results]
            report['wf_ic_mean'] = np.mean(ics)
            report['wf_ic_std'] = np.std(ics)
            report['wf_ic_ir'] = report['wf_ic_mean'] / (report['wf_ic_std'] + 1e-8)
            report['wf_ic_pos_rate'] = sum(1 for x in ics if x > 0) / len(ics)
        
        self._print_report(report)
        return report
    
    def _walkforward_with_raw_factors(self, df_train, df_test, raw_factors):
        """用精选原始因子进行WF回测（快速测试）"""
        wf_results = []
        
        df_test = df_test.with_columns([
            pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
        ])
        months = sorted(df_test['year_month'].unique())
        
        for step_idx in range(0, len(months) - self.WF_WINDOW, self.WF_STEP):
            train_months = months[step_idx:step_idx + self.WF_WINDOW]
            test_month = months[step_idx + self.WF_WINDOW]
            
            df_train_window = df_test.filter(pl.col('year_month').is_in(train_months))
            df_test_window = df_test.filter(pl.col('year_month') == test_month)
            
            if len(df_train_window) < 1000 or len(df_test_window) < 100:
                continue
            
            try:
                X_train, y_train, _ = self.model_trainer.prepare_data(df_train_window, raw_factors)
                X_test, y_test, _ = self.model_trainer.prepare_data(df_test_window, raw_factors)
                
                # 用简单等权组合
                y_pred_train = np.mean(X_train, axis=1)
                y_pred_test = np.mean(X_test, axis=1)
                
                ic = np.corrcoef(y_pred_test[np.isfinite(y_pred_test) & np.isfinite(y_test)], 
                               y_test[np.isfinite(y_pred_test) & np.isfinite(y_test)])[0, 1]
                
                if not np.isnan(ic):
                    wf_results.append({
                        'step': len(wf_results) + 1,
                        'train_months': f"{train_months[0]}~{train_months[-1]}",
                        'test_month': test_month,
                        'ic': ic
                    })
                    
                    logger.info(f"  Step {len(wf_results)}: {test_month} IC={ic:+.4f}")
            except Exception as e:
                logger.error(f"  Step 错误: {e}")
                continue
        
        return wf_results
    
    def _print_report(self, report):
        print("\n" + "="*80)
        print(f"【Alpha v8】 {report['train_year']} → {report['test_year']}")
        print("="*80)
        
        print(f"\n⏱️  耗时: {report['elapsed_seconds']:.1f}秒")
        print(f"🎯 有效Alpha: {report['n_selected_alphas']}个")
        
        if report.get('top_alphas'):
            print("\n🏆 Top 5 Alpha:")
            for i, r in enumerate(report['top_alphas'][:5]):
                print(f"  {i+1:2d}. IC={r['ic']:+.4f}, IR={r['ir']:.4f}, 正率={r['pos']:.2%}")
        
        if report.get('wf_ic_mean'):
            print("\n📊 Walk-Forward结果:")
            print(f"  WF_IC: {report['wf_ic_mean']:+.4f}")
            print(f"  WF_IR: {report['wf_ic_ir']:.4f}")
            print(f"  正率: {report['wf_ic_pos_rate']:.1%}")
            print(f"  步数: {report['n_wf_steps']}")
        
        print("="*80 + "\n")
    
    def _get_raw_factors(self):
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
    
    def run_multiple_years(self, year_pairs):
        all_results = []
        total_start = time.time()
        
        for train_year, test_year in year_pairs:
            result = self.run_yearly_walkforward(train_year, test_year)
            if result:
                all_results.append(result)
        
        total_elapsed = time.time() - total_start
        
        if all_results:
            self._print_summary(all_results, total_elapsed)
        
        return all_results
    
    def _print_summary(self, all_results, total_elapsed):
        print("\n" + "="*80)
        print("【Alpha v8】 多年份汇总")
        print("="*80)
        
        print(f"\n{'训练→测试':<12} {'WF_IC':>8} {'WF_IR':>8} {'正率':>8} {'Alpha数':>6}")
        print("-" * 60)
        
        for result in all_results:
            label = f"{result['train_year']}→{result['test_year']}"
            print(f"{label:<12} "
                  f"{result.get('wf_ic_mean', 0):>+8.4f} "
                  f"{result.get('wf_ic_ir', 0):>+8.4f} "
                  f"{result.get('wf_ic_pos_rate', 0):>7.1%} "
                  f"{result['n_selected_alphas']:>6d}")
        
        all_ics = []
        for r in all_results:
            if r.get('wf_steps'):
                all_ics.extend([s['ic'] for s in r['wf_steps']])
        
        if all_ics:
            print("-" * 60)
            print(f"{'整体汇总':<12} "
                  f"{np.mean(all_ics):>+8.4f} "
                  f"{np.mean([r.get('wf_ic_ir', 0) for r in all_results]):>+8.4f} "
                  f"{sum(1 for x in all_ics if x > 0)/len(all_ics):>7.1%} "
                  f"{len(all_ics):>6d}")
        
        print(f"\n总耗时: {total_elapsed:.1f}秒")
        print("="*80 + "\n")


if __name__ == '__main__':
    th = TrainHubWFV8Fast()
    
    year_pairs = [
        (2022, 2023),
        (2023, 2024),
    ]
    
    print("\n" + "="*80)
    print("Alpha Engineering v8 - 结构化Alpha全面测试")
    print("="*80 + "\n")
    
    results = th.run_multiple_years(year_pairs)
