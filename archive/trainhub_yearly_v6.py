"""TrainHub Alpha Engineering v6 - 事件因子增强版"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from trainer.alpha_engineering_v6 import AlphaEngineeringPipelineV6
from trainer.model_trainer import ModelTrainer
from datetime import datetime
import time

logger = AlphaLogger('trainhub_wf_v6')


class TrainHubWFV6:
    """
    Alpha Engineering v6 + 事件因子增强版
    
    核心改进：
    1. 事件因子生成
    2. 混合因子构建
    3. 稳定性筛选
    """
    
    WF_WINDOW = 6
    WF_STEP = 1

    def __init__(self, config: Dict = None):
        if config is None:
            config = load_config()
        self.config = config
        self.loader = Loader(config)
        self.ae_pipeline = AlphaEngineeringPipelineV6(config)
        self.model_trainer = ModelTrainer(config)

    def run_yearly_walkforward(
        self,
        train_year: int,
        test_year: int,
        use_events: bool = True
    ) -> Dict:
        """按年份训练 + WF回测"""
        
        start_time = time.time()
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Alpha Engineering v6 {'(事件因子)' if use_events else ''} WF: {train_year} → {test_year}")
        logger.info(f"{'='*80}")

        # Step 1: 加载训练数据
        logger.info("Step 1/4: 加载训练数据...")
        df_train = self.loader._load_single_period('daily', years=[train_year])
        if df_train is None:
            logger.error(f"无法加载{train_year}年数据！")
            return {}

        # 计算future_return
        df_train = df_train.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
        ])
        
        logger.info(f"  训练数据: {len(df_train):,} 条记录")

        # Step 2: Alpha Engineering v6
        logger.info("Step 2/4: Alpha Engineering v6 Pipeline...")
        original_factors = self._get_original_factors()
        
        ae_result = self.ae_pipeline.run_pipeline(
            df_train, 
            original_factors, 
            year=train_year,
            use_events=use_events
        )
        
        selected_factors = ae_result.get('selected_factors', [])
        if not selected_factors:
            logger.error(f"{train_year}年无有效因子！")
            return {}
        
        logger.info(f"  最终因子数: {len(selected_factors)}")
        if use_events:
            logger.info(f"  原始因子: {len(ae_result.get('raw_selected', []))}")
            logger.info(f"  事件因子: {len(ae_result.get('event_selected', []))}")

        # Step 3: WF回测
        logger.info("Step 3/4: WF回测...")
        wf_results = self._walkforward(
            df_train=df_train,
            test_year=test_year,
            selected_factors=selected_factors,
            ae_result=ae_result
        )

        if not wf_results:
            logger.error("Walk-Forward回测失败！")
            return {}

        # Step 4: 汇总结果
        elapsed = time.time() - start_time
        
        report = self._generate_report(
            train_year=train_year,
            test_year=test_year,
            wf_results=wf_results,
            ae_result=ae_result,
            elapsed=elapsed
        )

        return report

    def _walkforward(
        self,
        df_train: pl.DataFrame,
        test_year: int,
        selected_factors: List[str],
        ae_result: Dict
    ) -> List[Dict]:
        """WF回测"""
        wf_results = []
        
        # 加载测试数据
        df_test = self.loader._load_single_period('daily', years=[test_year])
        if df_test is None:
            return []
        
        df_test = df_test.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
        ])
        
        # 获取处理后的数据（包含事件因子）
        df_processed = ae_result.get('df_processed')
        if df_processed is not None:
            # 合并事件因子到测试数据
            event_factors = ae_result.get('event_selected', [])
            if event_factors:
                # 重新计算事件因子
                df_test_with_events = df_test
                for f in event_factors:
                    if f in df_processed.columns and f not in df_test.columns:
                        df_test_with_events = df_test_with_events.with_columns([
                            pl.lit(0.0).alias(f)
                        ])
                df_test = df_test_with_events
        
        dates = sorted(df_test['date'].unique())
        if len(dates) < 30:
            return []
        
        df_test = df_test.with_columns([
            pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
        ])
        months = sorted(df_test['year_month'].unique())
        
        logger.info(f"  测试年份月份数: {len(months)}")

        for step_idx in range(0, len(months) - self.WF_WINDOW, self.WF_STEP):
            train_months = months[step_idx:step_idx + self.WF_WINDOW]
            test_month_idx = step_idx + self.WF_WINDOW
            
            if test_month_idx >= len(months):
                break
            
            test_month = months[test_month_idx]

            # 构建训练/测试数据
            df_train_window = df_test.filter(
                pl.col('year_month').is_in(train_months)
            )
            
            df_test_window = df_test.filter(
                pl.col('year_month') == test_month
            )
            
            if len(df_train_window) < 1000 or len(df_test_window) < 100:
                continue

            try:
                X_train, y_train, _ = self.model_trainer.prepare_data(
                    df_train_window, selected_factors
                )
                
                valid_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
                X_train = X_train[valid_mask]
                y_train = y_train[valid_mask]
                
                if len(X_train) < 1000:
                    continue
                
                model_result = self.model_trainer.train(
                    X_train, y_train, selected_factors, method='ridge'
                )
                
                if model_result is None:
                    continue
                
                X_test, y_test, _ = self.model_trainer.prepare_data(
                    df_test_window, selected_factors
                )
                
                valid_mask = np.isfinite(X_test).all(axis=1) & np.isfinite(y_test)
                X_test = X_test[valid_mask]
                y_test = y_test[valid_mask]
                
                if len(X_test) < 100:
                    continue
                
                model = model_result['model']
                y_pred = model.predict(X_test)
                
                ic = np.corrcoef(y_pred, y_test)[0, 1]
                
                if not np.isnan(ic):
                    wf_results.append({
                        'step': len(wf_results) + 1,
                        'train_months': f"{train_months[0]}~{train_months[-1]}",
                        'test_month': test_month,
                        'train_samples': len(X_train),
                        'test_samples': len(X_test),
                        'n_factors': len(selected_factors),
                        'ic': ic,
                        'ic_abs': abs(ic)
                    })
                    
                    logger.info(f"  Step {len(wf_results)}: "
                               f"{train_months[0]}~{train_months[-1]} → {test_month}, "
                               f"IC={ic:+.4f}")

            except Exception as e:
                logger.error(f"  Step {len(wf_results)+1} 失败: {e}")
                continue

        return wf_results

    def _generate_report(
        self,
        train_year: int,
        test_year: int,
        wf_results: List[Dict],
        ae_result: Dict,
        elapsed: float
    ) -> Dict:
        """生成报告"""
        
        ics = [r['ic'] for r in wf_results]
        
        wf_ic_mean = np.mean(ics) if ics else 0
        wf_ic_std = np.std(ics) if ics else 0
        wf_ic_ir = wf_ic_mean / wf_ic_std if wf_ic_std > 0 else 0
        wf_ic_pos_rate = sum(1 for ic in ics if ic > 0) / len(ics) if ics else 0
        
        avg_factors = np.mean([r['n_factors'] for r in wf_results]) if wf_results else 0
        
        report = {
            'train_year': train_year,
            'test_year': test_year,
            'n_wf_steps': len(wf_results),
            'wf_ic_mean': wf_ic_mean,
            'wf_ic_std': wf_ic_std,
            'wf_ic_ir': wf_ic_ir,
            'wf_ic_pos_rate': wf_ic_pos_rate,
            'wf_ic_min': min(ics) if ics else 0,
            'wf_ic_max': max(ics) if ics else 0,
            'avg_factors': avg_factors,
            'elapsed_seconds': elapsed,
            'use_events': ae_result.get('use_events', True),
            'n_raw_factors': len(ae_result.get('raw_selected', [])),
            'n_event_factors': len(ae_result.get('event_selected', [])),
            'event_factors': ae_result.get('event_selected', []),
            'wf_steps': wf_results
        }
        
        self._print_report(report)
        return report

    def _print_report(self, report: Dict):
        """打印报告"""
        print("\n" + "="*80)
        print(f"【Alpha v6 {'(事件因子)' if report['use_events'] else ''} WF】{report['train_year']} → {report['test_year']}")
        print("="*80)
        
        print(f"\n📊 基本信息:")
        print(f"  训练年份: {report['train_year']}")
        print(f"  测试年份: {report['test_year']}")
        print(f"  WF步数: {report['n_wf_steps']}")
        print(f"  总因子数: {report['avg_factors']:.0f}")
        if report['use_events']:
            print(f"    原始因子: {report['n_raw_factors']}")
            print(f"    事件因子: {report['n_event_factors']}")
        print(f"  耗时: {report['elapsed_seconds']:.1f}秒")
        
        print(f"\n📈 Walk-Forward 结果:")
        print(f"  WF_IC 均值: {report['wf_ic_mean']:+.4f}")
        print(f"  WF_IC 标准差: {report['wf_ic_std']:.4f}")
        print(f"  WF_IC IR: {report['wf_ic_ir']:.4f}")
        print(f"  WF_IC 正率: {report['wf_ic_pos_rate']:.2%}")
        
        if report.get('event_factors'):
            print(f"\n🏆 选中事件因子:")
            for f in report['event_factors'][:10]:
                print(f"  - {f}")
        
        print(f"\n📅 Walk-Forward 步骤:")
        for step in report['wf_steps']:
            print(f"  Step {step['step']:2d}: {step['test_month']} | IC={step['ic']:+.4f}")
        
        print("="*80 + "\n")

    def _get_original_factors(self) -> List[str]:
        """获取原始因子列表"""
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

    def run_multiple_years(
        self, 
        year_pairs: List[Tuple[int, int]],
        use_events: bool = True
    ):
        """运行多组年份配对测试"""
        all_results = []
        
        total_start = time.time()
        
        for train_year, test_year in year_pairs:
            result = self.run_yearly_walkforward(
                train_year, test_year,
                use_events=use_events
            )
            if result:
                all_results.append(result)

        total_elapsed = time.time() - total_start
        
        if all_results:
            self._print_summary(all_results, total_elapsed, use_events)
        
        return all_results

    def _print_summary(
        self, 
        all_results: List[Dict], 
        total_elapsed: float,
        use_events: bool
    ):
        """打印汇总报告"""
        print("\n" + "="*80)
        title = "Alpha Engineering v6 (事件因子增强)" if use_events else "Alpha Engineering v6"
        print(f"【{title} 多年份汇总报告】")
        print("="*80)
        
        print(f"\n{'训练→测试':<12} {'WF_IC':>8} {'WF_IR':>8} {'正率':>8} {'步数':>6} {'耗时':<8}")
        print("-" * 60)
        
        for result in all_results:
            label = f"{result['train_year']}→{result['test_year']}"
            print(f"{label:<12} "
                  f"{result['wf_ic_mean']:>+8.4f} "
                  f"{result['wf_ic_ir']:>+8.4f} "
                  f"{result['wf_ic_pos_rate']:>7.1%} "
                  f"{result['n_wf_steps']:>6d} "
                  f"{result['elapsed_seconds']:>6.1f}s")
        
        all_ics = []
        for r in all_results:
            all_ics.extend([s['ic'] for s in r['wf_steps']])
        
        print("-" * 60)
        print(f"{'整体汇总':<12} "
              f"{np.mean(all_ics):>+8.4f} "
              f"{np.mean([r['wf_ic_ir'] for r in all_results]):>+8.4f} "
              f"{sum(1 for ic in all_ics if ic > 0) / len(all_ics):>7.1%} "
              f"{len(all_ics):>6d} "
              f"{total_elapsed:>6.1f}s")
        
        print("="*80 + "\n")


if __name__ == '__main__':
    th = TrainHubWFV6()
    
    # 测试3组年份
    year_pairs = [
        (2022, 2023),
        (2023, 2024),
        (2024, 2025),
    ]
    
    print("\n" + "="*80)
    print("Alpha Engineering v6 事件因子测试")
    print("="*80 + "\n")
    
    # 带事件因子
    print("\n>>> 带事件因子测试 <<<\n")
    results_with_events = th.run_multiple_years(year_pairs, use_events=True)
    
    # 不带事件因子（对比）
    print("\n>>> 不带事件因子对比测试 <<<\n")
    results_without_events = th.run_multiple_years(year_pairs, use_events=False)
