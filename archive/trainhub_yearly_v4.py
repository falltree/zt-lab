"""TrainHub Alpha Engineering v4 + WF内闭环筛选"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from trainer.alpha_engineering_v4 import AlphaEngineeringV4, AlphaEngineeringPipelineV4
from trainer.model_trainer import ModelTrainer
from datetime import datetime

logger = AlphaLogger('trainhub_wf_v4')

class TrainHubWFV4:
    """
    Alpha Engineering v4 + WF内闭环筛选
    
    核心改进：
    1. 稳定性筛选（IR + recent_IC > 0）
    2. WF内做筛选（不用全局）
    3. 市场状态感知
    4. 动态权重
    """
    
    WF_WINDOW = 6
    WF_STEP = 1

    def __init__(self, config: Dict = None):
        if config is None:
            config = load_config()
        self.config = config
        self.loader = Loader(config)
        self.ae = AlphaEngineeringV4(config)
        self.model_trainer = ModelTrainer(config)

    def run_yearly_walkforward(
        self,
        train_year: int,
        test_year: int
    ) -> Dict:
        """按年份训练 + WF内闭环回测"""
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Alpha Engineering v4 + WF闭环: {train_year} → {test_year}")
        logger.info(f"{'='*80}")

        # Step 1: 加载训练数据
        logger.info("Step 1/5: 加载训练数据...")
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

        # Step 2: 稳定性IC计算（只用训练数据）
        logger.info("Step 2/5: 计算稳定性IC...")
        original_factors = [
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
        
        stability_results = self.ae.calculate_stability_ic(df_train, original_factors)
        logger.info(f"  计算了 {len(stability_results)} 个因子的稳定性IC")

        # Step 3: WF内闭环筛选（关键改进！）
        logger.info("Step 3/5: WF内闭环筛选 + 回测...")
        wf_results = self._walkforward_with_inline_selection(
            df_train=df_train,
            test_year=test_year,
            stability_results=stability_results
        )

        if not wf_results:
            logger.error("Walk-Forward回测失败！")
            return {}

        # Step 4: 汇总结果
        logger.info("Step 4/5: 汇总结果...")
        report = self._generate_report(
            train_year=train_year,
            test_year=test_year,
            wf_results=wf_results,
            stability_results=stability_results
        )

        # Step 5: 输出
        logger.info("Step 5/5: 输出结果...")
        self._save_results(report)

        return report

    def _walkforward_with_inline_selection(
        self,
        df_train: pl.DataFrame,
        test_year: int,
        stability_results: Dict
    ) -> List[Dict]:
        """
        WF内闭环筛选（关键改进！）
        
        每一步都重新在训练集上筛选因子
        """
        wf_results = []
        
        # 加载测试年份数据
        df_test = self.loader._load_single_period('daily', years=[test_year])
        if df_test is None:
            return []
        
        df_test = df_test.with_columns([
            (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
        ])
        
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

            # === WF内闭环筛选（关键！）===
            # 只用当前训练窗口的数据筛选因子
            df_wf_train = df_train.filter(
                pl.col('date').cast(pl.String).str.slice(0, 7).is_in(train_months)
            )
            
            if len(df_wf_train) < 1000:
                continue
            
            # 在WF训练数据上重新计算IC
            wf_stability = self.ae.calculate_stability_ic(
                df_wf_train, 
                list(stability_results.keys())
            )
            
            # WF内筛选
            wf_selected = self.ae.select_by_stability(wf_stability)
            
            if not wf_selected:
                logger.warning(f"  Step {len(wf_results)+1}: WF内筛选后无因子")
                continue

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
                    df_train_window, wf_selected
                )
                
                valid_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
                X_train = X_train[valid_mask]
                y_train = y_train[valid_mask]
                
                if len(X_train) < 1000:
                    continue
                
                model_result = self.model_trainer.train(
                    X_train, y_train, wf_selected, method='ridge'
                )
                
                if model_result is None:
                    continue
                
                X_test, y_test, _ = self.model_trainer.prepare_data(
                    df_test_window, wf_selected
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
                        'n_factors': len(wf_selected),
                        'factors': wf_selected,
                        'ic': ic,
                        'ic_abs': abs(ic)
                    })
                    
                    logger.info(f"  Step {len(wf_results)}: "
                               f"训练{train_months[0]}~{train_months[-1]}, "
                               f"测试{test_month}, "
                               f"因子={len(wf_selected)}, "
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
        stability_results: Dict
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
            'wf_steps': wf_results
        }
        
        self._print_report(report)
        return report

    def _print_report(self, report: Dict):
        """打印报告"""
        print("\n" + "="*80)
        print(f"【Alpha v4 + WF闭环】{report['train_year']} → {report['test_year']}")
        print("="*80)
        
        print(f"\n📊 基本信息:")
        print(f"  训练年份: {report['train_year']}")
        print(f"  测试年份: {report['test_year']}")
        print(f"  WF步数: {report['n_wf_steps']}")
        print(f"  平均因子数: {report['avg_factors']:.1f}")
        
        print(f"\n📈 Walk-Forward 结果:")
        print(f"  WF_IC 均值: {report['wf_ic_mean']:+.4f}")
        print(f"  WF_IC 标准差: {report['wf_ic_std']:.4f}")
        print(f"  WF_IC IR: {report['wf_ic_ir']:.4f}")
        print(f"  WF_IC 正率: {report['wf_ic_pos_rate']:.2%}")
        print(f"  WF_IC 范围: [{report['wf_ic_min']:+.4f}, {report['wf_ic_max']:+.4f}]")
        
        print(f"\n📅 Walk-Forward 步骤详情:")
        for step in report['wf_steps']:
            print(f"  Step {step['step']:2d}: {step['train_months']} → {step['test_month']} | "
                  f"因子={step['n_factors']:2d} | IC={step['ic']:+.4f}")
        
        print("="*80 + "\n")

    def _save_results(self, report: Dict):
        """保存结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if report['wf_steps']:
            wf_df = pd.DataFrame(report['wf_steps'])
            output_path = f"storage/models/output/daily/walkforward"
            from pathlib import Path
            Path(output_path).mkdir(parents=True, exist_ok=True)
            wf_file = Path(output_path) / f"wf_v4_{report['train_year']}_{report['test_year']}_{timestamp}.csv"
            wf_df.to_csv(wf_file, index=False)
            logger.info(f"WF结果已保存: {wf_file}")

    def run_multiple_years(self, year_pairs: List[Tuple[int, int]]):
        """运行多组年份配对测试"""
        all_results = []
        
        for train_year, test_year in year_pairs:
            result = self.run_yearly_walkforward(train_year, test_year)
            if result:
                all_results.append(result)

        if all_results:
            self._print_summary(all_results)
        
        return all_results

    def _print_summary(self, all_results: List[Dict]):
        """打印汇总报告"""
        print("\n" + "="*80)
        print("【Alpha Engineering v4 + WF闭环 多年份汇总报告】")
        print("="*80)
        
        print(f"\n{'训练→测试':<12} {'WF_IC':>8} {'WF_IR':>8} {'正率':>8} {'步数':>6} {'平均因子':<8}")
        print("-" * 60)
        
        for result in all_results:
            label = f"{result['train_year']}→{result['test_year']}"
            print(f"{label:<12} "
                  f"{result['wf_ic_mean']:>+8.4f} "
                  f"{result['wf_ic_ir']:>+8.4f} "
                  f"{result['wf_ic_pos_rate']:>7.1%} "
                  f"{result['n_wf_steps']:>6d} "
                  f"{result['avg_factors']:>8.1f}")
        
        all_ics = []
        for r in all_results:
            all_ics.extend([s['ic'] for s in r['wf_steps']])
        
        print("-" * 60)
        print(f"{'整体汇总':<12} "
              f"{np.mean(all_ics):>+8.4f} "
              f"{np.mean([r['wf_ic_ir'] for r in all_results]):>+8.4f} "
              f"{sum(1 for ic in all_ics if ic > 0) / len(all_ics):>7.1%} "
              f"{len(all_ics):>6d} "
              f"{np.mean([r['avg_factors'] for r in all_results]):>8.1f}")
        
        print("="*80 + "\n")


if __name__ == '__main__':
    th = TrainHubWFV4()
    
    year_pairs = [
        (2018, 2019),
        (2019, 2020),
        (2020, 2021),
        (2021, 2022),
        (2022, 2023),
        (2023, 2024),
        (2024, 2025),
    ]
    
    results = th.run_multiple_years(year_pairs)
