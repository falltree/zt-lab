"""TrainHub Alpha Engineering v3 + Walk-Forward 回测"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Any, Tuple
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from trainer.ic_engine_v2 import ICEngineV2
from trainer.alpha_engineering import AlphaEngineering, AlphaEngineeringPipeline
from trainer.model_trainer import ModelTrainer
from trainer.output_engine import OutputEngine
from datetime import datetime

logger = AlphaLogger('trainhub_wf_v3')

class TrainHubWFV3:
    """Alpha Engineering v3 + Walk-Forward 回测"""
    
    WF_WINDOW = 6  # Walk-Forward 窗口（月）
    WF_STEP = 1   # 每月滚动一步

    def __init__(self, config: Dict = None):
        if config is None:
            config = load_config()
        self.config = config
        self.loader = Loader(config)
        self.ic_engine = ICEngineV2(config)
        self.ae_pipeline = AlphaEngineeringPipeline(config)
        self.model_trainer = ModelTrainer(config)
        self.output_engine = OutputEngine(config)

    def run_yearly_walkforward(
        self,
        train_year: int,
        test_year: int,
        periods: List[str] = None
    ) -> Dict[str, Any]:
        """按年份训练 + Walk-Forward 回测（使用Alpha Engineering v3）"""
        if periods is None:
            periods = ['daily']

        logger.info(f"\n{'='*80}")
        logger.info(f"Alpha Engineering v3 训练回测: {train_year} → {test_year}")
        logger.info(f"{'='*80}")

        # Step 1: 加载训练数据
        logger.info("Step 1/5: 加载训练数据...")
        df_train = self.loader._load_single_period('daily', years=[train_year])
        if df_train is None:
            logger.error(f"无法加载{train_year}年数据！")
            return {}

        logger.info(f"  训练数据: {len(df_train):,} 条记录")

        # Step 2: Alpha Engineering Pipeline
        logger.info("Step 2/5: Alpha Engineering Pipeline...")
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
        
        ae_result = self.ae_pipeline.run_pipeline(
            df_train,
            original_factors,
            use_clustering=True,
            preprocess_method='rank'
        )
        
        final_factors = ae_result.get('final_factors', [])
        if not final_factors:
            logger.error(f"{train_year}年无有效因子！")
            return {}
        
        logger.info(f"  最终因子数: {len(final_factors)}")
        logger.info(f"  最终因子: {final_factors}")
        logger.info(f"  Alpha IC: {ae_result.get('final_alpha_ic', 0):.4f}")

        # Step 3: Walk-Forward回测
        logger.info(f"Step 3/5: Walk-Forward回测 ({self.WF_WINDOW}月窗口, {self.WF_STEP}月步长)...")
        wf_results = self._walkforward_test(
            test_year=test_year,
            final_factors=final_factors,
            ae_result=ae_result
        )

        if not wf_results or len(wf_results) == 0:
            logger.error("Walk-Forward回测失败！")
            return {}

        # Step 4: 汇总结果
        logger.info("Step 4/5: 汇总结果...")
        report = self._generate_report(
            train_year=train_year,
            test_year=test_year,
            final_factors=final_factors,
            wf_results=wf_results,
            ae_result=ae_result
        )

        # Step 5: 输出
        logger.info("Step 5/5: 输出结果...")
        self._save_results(report, ae_result)

        return report

    def _walkforward_test(
        self,
        test_year: int,
        final_factors: List[str],
        ae_result: Dict
    ) -> List[Dict]:
        """Walk-Forward 回测"""
        wf_results = []
        
        # 加载测试年份全量数据
        df_test = self.loader._load_single_period('daily', years=[test_year])
        if df_test is None:
            return []

        # 预处理测试数据
        df_test_processed = ae_result['df_processed']
        df_test = df_test.join(
            df_test_processed.select(['date', 'symbol_index'] + final_factors),
            on=['date', 'symbol_index'],
            how='left'
        )

        # 获取测试年份的月份列表
        dates = sorted(df_test['date'].unique())
        if len(dates) < 30:
            logger.warning(f"测试年份数据不足: {len(dates)}天")
            return []

        # 按月份分组
        df_test = df_test.with_columns([
            pl.col('date').cast(pl.String).str.slice(0, 7).alias('year_month')
        ])
        months = sorted(df_test['year_month'].unique())
        
        logger.info(f"  测试年份月份数: {len(months)}")

        # Walk-Forward滚动
        for step_idx in range(0, len(months) - self.WF_WINDOW, self.WF_STEP):
            # 训练窗口
            train_months = months[step_idx:step_idx + self.WF_WINDOW]
            
            # 测试月份
            test_month_idx = step_idx + self.WF_WINDOW
            if test_month_idx >= len(months):
                break
                
            test_month = months[test_month_idx]

            # 构建训练数据
            df_train_window = df_test.filter(
                pl.col('year_month').is_in(train_months)
            )

            if len(df_train_window) < 1000:
                continue

            # 构建测试数据
            df_test_window = df_test.filter(
                pl.col('year_month') == test_month
            )

            if len(df_test_window) < 100:
                continue

            # 使用Alpha Engineering的IC权重
            ic_weights = ae_result.get('ic_weights', {})
            
            try:
                # 训练模型（使用预处理后的数据）
                X_train, y_train, _ = self.model_trainer.prepare_data(
                    df_train_window, final_factors
                )
                
                # 数据清洗
                valid_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
                X_train = X_train[valid_mask]
                y_train = y_train[valid_mask]

                if len(X_train) < 1000:
                    continue

                model_result = self.model_trainer.train(
                    X_train, y_train, final_factors, method='ridge'
                )
                
                if model_result is None:
                    continue

                # 测试预测
                X_test, y_test, _ = self.model_trainer.prepare_data(
                    df_test_window, final_factors
                )
                
                valid_mask = np.isfinite(X_test).all(axis=1) & np.isfinite(y_test)
                X_test = X_test[valid_mask]
                y_test = y_test[valid_mask]

                if len(X_test) < 100:
                    continue

                model = model_result['model']
                y_pred = model.predict(X_test)

                # 计算IC
                ic = np.corrcoef(y_pred, y_test)[0, 1]
                
                if not np.isnan(ic):
                    wf_results.append({
                        'step': len(wf_results) + 1,
                        'train_months': f"{train_months[0]}~{train_months[-1]}",
                        'test_month': test_month,
                        'train_samples': len(X_train),
                        'test_samples': len(X_test),
                        'ic': ic,
                        'ic_abs': abs(ic)
                    })
                    
                    logger.info(f"  Step {len(wf_results)}: "
                               f"训练{train_months[0]}~{train_months[-1]}, "
                               f"测试{test_month}, "
                               f"IC={ic:.4f}")

            except Exception as e:
                logger.error(f"  Step {len(wf_results)+1} 失败: {e}")
                continue

        return wf_results

    def _generate_report(
        self,
        train_year: int,
        test_year: int,
        final_factors: List[str],
        wf_results: List[Dict],
        ae_result: Dict
    ) -> Dict:
        """生成报告"""
        
        # 计算WF汇总指标
        ics = [r['ic'] for r in wf_results]
        
        wf_ic_mean = np.mean(ics) if ics else 0
        wf_ic_std = np.std(ics) if ics else 0
        wf_ic_ir = wf_ic_mean / wf_ic_std if wf_ic_std > 0 else 0
        wf_ic_pos_rate = sum(1 for ic in ics if ic > 0) / len(ics) if ics else 0
        
        report = {
            'train_year': train_year,
            'test_year': test_year,
            'final_factors': final_factors,
            'n_final': len(final_factors),
            'n_wf_steps': len(wf_results),
            'wf_ic_mean': wf_ic_mean,
            'wf_ic_std': wf_ic_std,
            'wf_ic_ir': wf_ic_ir,
            'wf_ic_pos_rate': wf_ic_pos_rate,
            'wf_ic_min': min(ics) if ics else 0,
            'wf_ic_max': max(ics) if ics else 0,
            'wf_steps': wf_results,
            'alpha_ic': ae_result.get('final_alpha_ic', 0),
            'layers': ae_result.get('layers', {})
        }
        
        # 打印报告
        self._print_report(report)
        
        return report

    def _print_report(self, report: Dict):
        """打印报告"""
        print("\n" + "="*80)
        print(f"【Alpha Engineering v3 + WF 回测】{report['train_year']} → {report['test_year']}")
        print("="*80)
        
        print(f"\n📊 基本信息:")
        print(f"  训练年份: {report['train_year']}")
        print(f"  测试年份: {report['test_year']}")
        print(f"  最终因子数: {report['n_final']}")
        print(f"  WF步数: {report['n_wf_steps']}")
        
        print(f"\n🏆 最终因子:")
        print(f"  {report['final_factors']}")
        
        print(f"\n📈 Alpha Engineering 结果:")
        print(f"  Alpha IC: {report['alpha_ic']:.4f}")
        
        print(f"\n📈 Walk-Forward 结果:")
        print(f"  WF_IC 均值: {report['wf_ic_mean']:.4f}")
        print(f"  WF_IC 标准差: {report['wf_ic_std']:.4f}")
        print(f"  WF_IC IR: {report['wf_ic_ir']:.4f}")
        print(f"  WF_IC 正率: {report['wf_ic_pos_rate']:.2%}")
        print(f"  WF_IC 范围: [{report['wf_ic_min']:.4f}, {report['wf_ic_max']:.4f}]")
        
        print(f"\n📅 Walk-Forward 步骤详情:")
        for step in report['wf_steps']:
            print(f"  Step {step['step']:2d}: {step['train_months']} → {step['test_month']} | "
                  f"IC={step['ic']:+.4f} | 样本={step['test_samples']:,}")
        
        print("="*80 + "\n")

    def _save_results(self, report: Dict, ae_result: Dict):
        """保存结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存WF结果
        if report['wf_steps']:
            wf_df = pd.DataFrame(report['wf_steps'])
            output_path = self.output_engine.output_dir / 'daily' / 'walkforward'
            output_path.mkdir(parents=True, exist_ok=True)
            wf_file = output_path / f"wf_v3_{report['train_year']}_{report['test_year']}_{timestamp}.csv"
            wf_df.to_csv(wf_file, index=False)
            logger.info(f"WF结果已保存: {wf_file}")

    def run_multiple_years(self, year_pairs: List[Tuple[int, int]]):
        """运行多组年份配对测试"""
        all_results = []
        
        for train_year, test_year in year_pairs:
            result = self.run_yearly_walkforward(train_year, test_year)
            if result:
                all_results.append(result)

        # 汇总报告
        if all_results:
            self._print_summary(all_results)
        
        return all_results

    def _print_summary(self, all_results: List[Dict]):
        """打印汇总报告"""
        print("\n" + "="*80)
        print("【Alpha Engineering v3 多年份 Walk-Forward 测试汇总报告】")
        print("="*80)
        
        print(f"\n{'训练→测试':<12} {'WF_IC':>8} {'WF_IR':>8} {'正率':>8} {'步数':>6} {'因子数':<6}")
        print("-" * 60)
        
        for result in all_results:
            label = f"{result['train_year']}→{result['test_year']}"
            print(f"{label:<12} "
                  f"{result['wf_ic_mean']:>+8.4f} "
                  f"{result['wf_ic_ir']:>+8.4f} "
                  f"{result['wf_ic_pos_rate']:>7.1%} "
                  f"{result['n_wf_steps']:>6d} "
                  f"{result['n_final']:>6d}")
        
        # 整体统计
        all_ics = []
        for r in all_results:
            all_ics.extend([s['ic'] for s in r['wf_steps']])
        
        print("-" * 60)
        print(f"{'整体汇总':<12} "
              f"{np.mean(all_ics):>+8.4f} "
              f"{np.mean([r['wf_ic_ir'] for r in all_results]):>+8.4f} "
              f"{sum(1 for ic in all_ics if ic > 0) / len(all_ics):>7.1%} "
              f"{len(all_ics):>6d} "
              f"{np.mean([r['n_final'] for r in all_results]):>6.1f}")
        
        print("="*80 + "\n")


if __name__ == '__main__':
    th = TrainHubWFV3()
    
    # 运行2018-2025所有年份配对测试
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
