import sys
import signal
import pandas as pd
import polars as pl
import random
from typing import Dict, List, Optional, Any
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from trainer.ic_engine import ICEngine
from trainer.ic_engine_v2 import ICEngineV2
from trainer.model_trainer import ModelTrainer
from trainer.walkforward import WalkForward
from trainer.output_engine import OutputEngine
from trainer.state_manager import StateManager, TrainState
from trainer.regime_engine import RegimeEngine
from trainer.regime_learner import RegimeLearner
from trainer.dynamic_alpha import DynamicAlpha
from trainer.dynamic_weight_engine import DynamicWeightEngine
from trainer.signal_enhancer import SignalEnhancer
from trainer.adaptive_trainer import AdaptiveTrainer

from engines.multi_freq_feature_builder import MultiFreqFeatureBuilder

# Alpha Factory导入
from alpha.alpha_generator import AlphaGenerator
from alpha.alpha_audit import alpha_pre_audit
from alpha.alpha_combiner import combine_alphas, combine_multi

# 事件驱动Alpha Factory导入
from trainer.event_engine_v2 import EventEngineV2
from trainer.alpha_generator import AlphaGenerator as EventAlphaGenerator
from trainer.ic_engine_matrix import ICEngineMatrix
from trainer.alpha_audit import AlphaAudit
from trainer.alpha_selector import AlphaSelector
from trainer.alpha_combiner import AlphaCombiner
from trainer.risk_manager import RiskManager
from trainer.debug_dashboard import DebugDashboard
from trainer.event_audit import EventAudit
from trainer.event_registry import EventRegistry
from trainer.alpha_semantic_generator import AlphaSemanticGenerator
from trainer.alpha_semantic_filter import AlphaSemanticFilter
from trainer.state_encoder import StateEncoder
from trainer.event_mining import EventMining
from trainer.event_evaluator import EventEvaluator
from trainer.event_selector import EventSelector
from trainer.regime_engine import RegimeEngine
from trainer.ic_by_regime import ICByRegime
from trainer.regime_selector import RegimeSelector
from trainer.regime_weight import RegimeWeight
from trainer.event_engine_v3 import EventEngineV3
from trainer.decay_engine import DecayEngine
from trainer.ic_engine_v4 import ICEngineV4
from trainer.continuous_alpha_generator import ContinuousAlphaGenerator

logger = AlphaLogger('trainhub')

class TrainHub:
    """TrainHub - 统一训练入口"""

    def __init__(self, config: Dict = None, periods: List[str] = None, ic_version: str = 'v2'):
        if config is None:
            config = load_config()

        self.config = config
        self.periods = periods or ['daily', 'min60']
        self.ic_version = ic_version

        self.loader = Loader(config, periods=self.periods)
        self.multi_freq_builder = MultiFreqFeatureBuilder(config)

        if ic_version == 'v2':
            self.ic_engine = ICEngineV2(config)
            logger.info("Using ICEngine v2 (state-change based)")
        else:
            self.ic_engine = ICEngine(config)
            logger.info("Using ICEngine v1 (absolute value based)")

        self.model_trainer = ModelTrainer(config)
        self.walkforward = WalkForward(config)
        self.output_engine = OutputEngine(config)
        self.state_manager = StateManager(config)

        self._setup_interrupt_handler()

        self.data_cache = {}
        self.current_results = {}

    def _setup_interrupt_handler(self):
        """设置中断信号处理器"""
        def handler(signum, frame):
            logger.warning("Interrupt received, saving checkpoint...")
            self.state_manager.interrupt_training()
            self.state_manager.save_checkpoint()
            sys.exit(1)

        try:
            signal.signal(signal.SIGINT, handler)
        except Exception:
            pass

    def run(
        self,
        train_range: str = None,
        test_range: str = None,
        mode: str = 'default',
        periods: List[str] = None,
        methods: List[str] = None,
        incremental: bool = False,
        force: bool = False,
        years: List[int] = None,
        window: str = None,
        include_events: bool = True
    ) -> Dict[str, Any]:
        """
        统一训练入口 - 支持参数化控制

        新接口（推荐）：
            th.run("2021", "2022", mode="adaptive")           # 年度训练
            th.run("2020~2022", "2023", mode="adaptive")     # 多年训练
            th.run(window="6M", mode="adaptive")              # 滚动窗口

        参数说明：
            train_range: 训练时间范围，支持 "2021" 或 "2020~2022"
            test_range: 测试时间范围，支持 "2022" 或 "2022~2023"
            mode: 运行模式
                - 'default': 默认模式
                - 'alpha_factory': Alpha工厂
                - 'alpha_factory_multi': 多周期Alpha工厂
                - 'alpha_factory_rolling': 滚动Alpha工厂
                - 'adaptive': 自适应模式（Regime+动态权重+事件因子）
                - 'event_only': 仅事件因子模式
                - 'signal_only': 仅生成信号
            window: 滚动窗口大小，如 "6M", "1Y"
            include_events: 是否包含事件因子（默认True）
        """
        if train_range and '~' in train_range:
            start_year, end_year = train_range.split('~')
            years = list(range(int(start_year), int(end_year) + 1))
        elif train_range:
            years = [int(train_range)]

        if mode == 'alpha_factory':
            logger.info("Running in Event-Driven Alpha Factory mode (Auto Evolution)")
            return self.run_alpha_factory_event(years=years)
        elif mode == 'alpha_factory_multi':
            logger.info("Running in Multi-Frequency Alpha Factory mode")
            return self.run_alpha_factory_multi(periods=periods, years=years)
        elif mode == 'alpha_factory_rolling':
            logger.info("Running in Rolling Window Alpha Factory mode")
            return self.run_alpha_factory_rolling()
        elif mode == 'adaptive':
            logger.info(f"Running in Adaptive mode (Regime + Dynamic Alpha + Events)")
            return self.run_adaptive(
                periods=periods,
                years=years,
                train_range=train_range,
                test_range=test_range,
                include_events=include_events
            )
        elif mode == 'event_only':
            logger.info("Running in Event Only mode")
            return self.run_event_analysis(periods=periods, years=years)
        elif mode == 'signal_only':
            logger.info("Running in Signal Only mode (using saved weights)")
            return self._run_signal_only(periods=periods)
        elif mode == 'combo':
            logger.info("Running in Alpha Combo mode (Alpha Factory + Combination + Risk Control)")
            return self.run_alpha_combo(years=years)
        elif mode == 'semantic_alpha':
            logger.info("Running in Semantic Alpha mode (Template-driven + Meaningful Combinations)")
            return self.run_semantic_alpha(years=years)
        elif mode == 'event_mining':
            logger.info("Running in Event Mining mode (Automatic Event Discovery)")
            return self.run_event_mining(years=years)
        elif mode == 'regime_adaptive':
            logger.info("Running in Regime Adaptive mode (Market State Auto-Switch)")
            return self.run_regime_adaptive(
                years=years,
                train_range=train_range,
                test_range=test_range
            )
        elif mode == 'continuous_rank_ic':
            logger.info("Running in Continuous + Rank IC mode (Optimized for better performance)")
            return self.run_continuous_rank_ic(
                years=years,
                train_range=train_range,
                test_range=test_range
            )

        if periods is None:
            periods = self.periods

        if methods is None:
            methods = ['linear', 'ridge']

        self.state_manager.update_status(TrainState.LOADING)
        self.state_manager.update_task('full_training')

        try:
            if incremental and not force:
                return self.run_incremental(periods=periods, methods=methods, mode=mode)
            else:
                return self._run_full_pipeline(periods=periods, methods=methods, force=force, years=years)

        except KeyboardInterrupt:
            logger.warning("Training interrupted by user")
            self.state_manager.interrupt_training()
            return None
        except Exception as e:
            logger.error(f"Training failed: {e}")
            self.state_manager.fail_training(str(e))
            raise

    def _run_full_pipeline(
        self,
        periods: List[str],
        methods: List[str],
        force: bool = False,
        years: List[int] = None
    ) -> Dict[str, Any]:
        """完整训练流程"""
        checkpoint = self.state_manager.get_checkpoint()

        if checkpoint.get('data_loaded') and not force:
            logger.info("Loading data from checkpoint...")
            data_cache = checkpoint.get('loader_state', {})
        else:
            self.state_manager.update_progress(5, "Loading data...")
            data_cache = self._load_data(periods, years=years)

        self.state_manager.mark_data_loaded()
        self.state_manager.update_checkpoint('loader_state', data_cache)

        if checkpoint.get('ic_computed') and not force:
            logger.info("Using cached IC results...")
            ic_results = checkpoint.get('ic_state', {})
        else:
            self.state_manager.update_status(TrainState.IC_COMPUTING)
            self.state_manager.update_progress(20, "Computing IC...")
            ic_results = self._compute_ic(data_cache)

        self.state_manager.set_ic_results(ic_results)

        significant_factors = self.ic_engine.select_significant_factors(ic_results)
        self.state_manager.set_significant_factors(significant_factors)

        if not significant_factors:
            logger.warning("No significant factors found")
            self.state_manager.add_warning("No significant factors found")
            return None

        self.state_manager.update_status(TrainState.MODEL_TRAINING)
        self.state_manager.update_progress(50, "Training models...")

        primary_period = periods[0] if periods else 'daily'
        df = data_cache.get(primary_period)

        if df is None:
            logger.error(f"No data for period {primary_period}")
            return None

        X, y, dates = self.model_trainer.prepare_data(df, significant_factors)

        model_results = self.model_trainer.train_multi_models(
            X, y, significant_factors, methods=methods
        )

        self.state_manager.mark_models_trained()
        self.state_manager.update_checkpoint('model_state', model_results)

        best_method = self._select_best_model(model_results)
        best_result = model_results.get(best_method, {})

        self.state_manager.add_model_path(best_method, self.output_engine.export_model(
            best_result, period=primary_period, method=best_method
        ))

        alpha_df = self.model_trainer.predict_alpha(df, significant_factors, best_result['model'])
        self.current_results['alpha_df'] = alpha_df

        self.state_manager.update_progress(70, "Running WalkForward...")

        wf_results = self.walkforward.run_walkforward(df, significant_factors)
        wf_summary = self.walkforward.get_summary(wf_results)
        self.state_manager.set_walkforward_results(wf_results)

        self.state_manager.update_status(TrainState.OUTPUTTING)
        self.state_manager.update_progress(85, "Exporting results...")

        self._export_results(
            ic_results=ic_results,
            ic_summary=self.ic_engine.get_ic_summary(ic_results),
            model_results=model_results,
            wf_results=wf_results,
            wf_summary=wf_summary,
            alpha_df=alpha_df,
            period=primary_period
        )

        self.state_manager.update_progress(100)
        self.state_manager.complete_training()

        self.state_manager.save_to_history({
            'type': 'full_training',
            'periods': periods,
            'methods': methods,
            'n_factors': len(significant_factors),
            'best_method': best_method,
            'wf_summary': wf_summary
        })

        logger.info("Full training pipeline completed!")

        return {
            'ic_results': ic_results,
            'significant_factors': significant_factors,
            'model_results': model_results,
            'wf_results': wf_results,
            'wf_summary': wf_summary,
            'alpha_df': alpha_df
        }

    def run_incremental(
        self,
        periods: List[str] = None,
        methods: List[str] = None,
        mode: str = 'default'
    ) -> Dict[str, Any]:
        """增量训练 - 仅训练新日期数据

        Args:
            periods: 数据周期
            methods: 训练方法
            mode: 训练模式 ('default', 'adaptive')
        """
        if mode == 'adaptive':
            logger.info("Running Adaptive Incremental Training")
            return self._run_adaptive_incremental(periods)

        if periods is None:
            periods = self.periods

        self.state_manager.update_task('incremental_training', 'incremental')

        checkpoint = self.state_manager.get_checkpoint()

        if not checkpoint.get('models_trained'):
            logger.warning("No existing model found, running full training")
            return self._run_full_pipeline(periods, methods or ['linear'])

        incremental_date = self.state_manager.state.get('incremental_date')
        if not incremental_date:
            logger.warning("No incremental date found, running full training")
            return self._run_full_pipeline(periods, methods or ['linear'])

        data_cache = self._load_data(periods)

        ic_results = checkpoint.get('ic_state', {})
        significant_factors = self.state_manager.state.get('significant_factors', [])

        if not significant_factors:
            logger.warning("No significant factors from previous run")
            return None

        primary_period = periods[0]
        df = data_cache.get(primary_period)

        if df is None:
            return None

        new_data = df.filter(pl.col('date') > incremental_date)

        if len(new_data) < 50:
            logger.info("No new data since last training")
            return None

        logger.info(f"Training on {len(new_data)} new records since {incremental_date}")

        X, y, dates = self.model_trainer.prepare_data(new_data, significant_factors)

        existing_model = self.model_trainer.load_latest_model(primary_period)
        if existing_model and 'model' in existing_model:
            model_result = self.model_trainer.train(
                X, y, significant_factors,
                method='ridge',
                incremental=True,
                existing_model=existing_model['model']
            )
        else:
            model_result = self.model_trainer.train(X, y, significant_factors, method='linear')

        self.state_manager.set_incremental_date(str(df['date'].max()))

        self.state_manager.add_model_path(
            'incremental',
            self.output_engine.export_model(model_result, period=primary_period, tag='incremental')
        )

        alpha_df = self.model_trainer.predict_alpha(df, significant_factors, model_result['model'])

        wf_results = self.walkforward.run_incremental_walkforward(
            df, significant_factors, model_result['model'], incremental_date
        )

        self._export_results(
            ic_results=ic_results,
            ic_summary=self.ic_engine.get_ic_summary(ic_results),
            model_results={'incremental': model_result},
            wf_results=wf_results,
            wf_summary=None,
            alpha_df=alpha_df,
            period=primary_period
        )

        self.state_manager.complete_training()

        self.state_manager.save_to_history({
            'type': 'incremental',
            'incremental_date': incremental_date,
            'new_date': str(df['date'].max()),
            'n_new_records': len(new_data)
        })

        logger.info("Incremental training completed!")

        return {
            'model_result': model_result,
            'alpha_df': alpha_df,
            'wf_results': wf_results
        }

    def compute_ic(
        self,
        periods: List[str] = None,
        factor_list: List[str] = None
    ) -> Dict[str, Dict]:
        """单独 IC 计算"""
        if periods is None:
            periods = self.periods

        self.state_manager.update_task('ic_computation')
        self.state_manager.update_status(TrainState.IC_COMPUTING)

        data_cache = self._load_data(periods)

        ic_results = self._compute_ic(data_cache, factor_list)

        self.state_manager.set_ic_results(ic_results)

        ic_summary = self.ic_engine.get_ic_summary(ic_results)

        for period in periods:
            if period in data_cache:
                self.output_engine.export_ic_results(ic_results, period=period)
                self.output_engine.export_ic_summary(ic_summary, period=period)

        self.state_manager.complete_training()

        self.state_manager.save_to_history({
            'type': 'ic_computation',
            'periods': periods,
            'n_factors': len(ic_results)
        })

        logger.info("IC computation completed!")

        return ic_results

    def walkforward_test(
        self,
        periods: List[str] = None,
        factor_list: List[str] = None,
        n_steps: int = None
    ) -> Dict[str, pd.DataFrame]:
        """Walk-forward 回测"""
        if periods is None:
            periods = self.periods

        self.state_manager.update_task('walkforward_test')
        self.state_manager.update_status(TrainState.WALKFORWARD)

        checkpoint = self.state_manager.get_checkpoint()

        if checkpoint.get('ic_computed'):
            ic_results = checkpoint.get('ic_state', {})
            if factor_list is None:
                factor_list = self.ic_engine.select_significant_factors(ic_results)
        elif factor_list is None:
            data_cache = self._load_data(periods)
            ic_results = self._compute_ic(data_cache)
            factor_list = self.ic_engine.select_significant_factors(ic_results)

        if not factor_list:
            logger.warning("No factors provided and none selected from IC")
            return None

        data_cache = self._load_data(periods)

        primary_period = periods[0]
        df = data_cache.get(primary_period)

        if n_steps:
            original_steps = self.walkforward.n_steps
            self.walkforward.n_steps = n_steps

        wf_results = self.walkforward.run_walkforward(df, factor_list)

        if n_steps:
            self.walkforward.n_steps = original_steps

        wf_summary = self.walkforward.get_summary(wf_results)

        self.state_manager.set_walkforward_results(wf_results)

        self.output_engine.export_walkforward_results(wf_results, period=primary_period)

        self.state_manager.complete_training()

        self.state_manager.save_to_history({
            'type': 'walkforward',
            'period': primary_period,
            'n_factors': len(factor_list),
            'wf_summary': wf_summary
        })

        logger.info("WalkForward test completed!")

        return {
            'wf_results': wf_results,
            'wf_summary': wf_summary
        }

    def output_alpha(
        self,
        periods: List[str] = None,
        factor_list: List[str] = None,
        method: str = 'ridge'
    ) -> str:
        """输出 Alpha 值和模型文件"""
        if periods is None:
            periods = self.periods

        self.state_manager.update_task('alpha_output')
        self.state_manager.update_status(TrainState.OUTPUTTING)

        checkpoint = self.state_manager.get_checkpoint()

        if checkpoint.get('models_trained'):
            model_result = self.model_trainer.load_latest_model(periods[0])
            if model_result and 'factor_list' in model_result:
                factor_list = model_result['factor_list']
        elif factor_list is None:
            logger.error("No model found and no factor list provided")
            return None

        data_cache = self._load_data(periods)

        primary_period = periods[0]
        df = data_cache.get(primary_period)

        if model_result is None:
            ic_results = checkpoint.get('ic_state', {})
            if not ic_results:
                ic_results = self._compute_ic(data_cache)

            significant_factors = self.ic_engine.select_significant_factors(ic_results)
            if not significant_factors:
                logger.error("No significant factors")
                return None

            X, y, dates = self.model_trainer.prepare_data(df, significant_factors)
            model_result = self.model_trainer.train(X, y, significant_factors, method=method)

        model = model_result.get('model') if isinstance(model_result, dict) else None
        if model is None:
            logger.error("Invalid model result")
            return None

        factors = model_result.get('factor_list', factor_list)

        alpha_df = self.model_trainer.predict_alpha(df, factors, model)

        alpha_path = self.output_engine.export_alpha_scores(alpha_df, period=primary_period)

        model_path = self.output_engine.export_model(model_result, period=primary_period, method=method)

        self.state_manager.add_model_path(method, model_path)

        self.state_manager.complete_training()

        self.state_manager.save_to_history({
            'type': 'alpha_output',
            'period': primary_period,
            'method': method,
            'alpha_path': alpha_path,
            'model_path': model_path
        })

        logger.info(f"Alpha output completed! Path: {alpha_path}")

        return alpha_path

    def show_state(self):
        """显示训练状态"""
        return self.state_manager.show_state()

    def _load_data(self, periods: List[str], years: List[int] = None) -> Dict[str, pl.DataFrame]:
        """加载数据"""
        logger.info(f"Loading data for periods: {periods}")

        data = {}
        for period in periods:
            if period == 'min60':
                continue
            if years:
                df = self.loader._load_single_period(period, years=years)
            else:
                df = self.loader.load_latest_years(period, n_years=3)
            if df is not None:
                data[period] = df

        if not data:
            logger.error("No data loaded!")
            return {}

        for period, df in data.items():
            logger.info(f"Loaded {period}: {len(df)} records")

        return data

    def _compute_ic(
        self,
        data_cache: Dict[str, pl.DataFrame],
        factor_list: List[str] = None
    ) -> Dict[str, Dict]:
        """计算IC"""
        primary_period = self.periods[0] if self.periods else 'daily'
        df = data_cache.get(primary_period)

        if df is None:
            logger.error(f"No data for primary period {primary_period}")
            return {}

        ic_results = self.ic_engine.calculate_ic(df, factor_list=factor_list)

        return ic_results

    def _select_best_model(self, model_results: Dict[str, Dict]) -> str:
        """选择最佳模型"""
        if not model_results:
            return 'linear'

        best_method = 'linear'
        best_score = -float('inf')

        for method, result in model_results.items():
            score = result.get('mean_cv_score', 0)
            if score > best_score:
                best_score = score
                best_method = method

        logger.info(f"Best model: {best_method} (CV R2: {best_score:.4f})")
        return best_method

    def _export_results(
        self,
        ic_results: Dict,
        ic_summary: pd.DataFrame,
        model_results: Dict,
        wf_results: Any,
        wf_summary: Dict,
        alpha_df: pl.DataFrame,
        period: str
    ):
        """导出所有结果"""
        self.output_engine.export_ic_results(ic_results, period=period)
        self.output_engine.export_ic_summary(ic_summary, period=period)

        for method, result in model_results.items():
            weights = result.get('weights', {})
            if weights:
                self.output_engine.export_model_weights(weights, period=period, method=method)

        if wf_results is not None:
            self.output_engine.export_walkforward_results(wf_results, period=period)

        if alpha_df is not None:
            self.output_engine.export_alpha_scores(alpha_df, period=period)

        top_stocks = self._get_top_stocks(alpha_df)

        best_method = self._select_best_model(model_results)
        best_weights = model_results.get(best_method, {}).get('weights')

        if best_weights:
            weights_df = pd.DataFrame({
                'factor': list(best_weights.keys()),
                'weight': list(best_weights.values())
            }).sort_values('weight', ascending=False)
        else:
            weights_df = None

        self.output_engine.generate_report(
            ic_summary=ic_summary,
            top_stocks=top_stocks,
            model_weights=weights_df,
            walkforward_summary=wf_summary,
            walkforward_results=wf_results if isinstance(wf_results, pd.DataFrame) else None,
            period=period
        )

    def _get_top_stocks(self, alpha_df: pl.DataFrame, top_n: int = None) -> pd.DataFrame:
        """获取Top N股票"""
        if top_n is None:
            top_n = self.config['trainer'].get('top_n', 50)

        if alpha_df is None:
            return pd.DataFrame()

        if 'alpha_score' not in alpha_df.columns:
            return pd.DataFrame()

        latest_date = alpha_df['date'].max()
        latest_data = alpha_df.filter(pl.col('date') == latest_date)

        latest_data = latest_data.drop_nulls(subset=['alpha_score'])
        latest_data = latest_data.sort('alpha_score', descending=True)

        top_stocks = latest_data.head(top_n).to_pandas()

        top_stocks['weight'] = 1.0 / len(top_stocks)
        top_stocks['cumulative_weight'] = top_stocks['weight'].cumsum()

        return top_stocks

    def run_alpha_factory(self, periods: List[str] = None, years: List[int] = None):
        """
        Alpha工厂模式：完整生成 + 审计 + WalkForward + 组合

        Args:
            periods: 周期列表
            years: 年份列表
        """
        if periods is None:
            periods = self.periods

        # Step 1: 加载数据
        self.state_manager.update_status(TrainState.LOADING)
        self.state_manager.update_progress(5, "Loading data...")

        data_cache = self._load_data(periods, years=years)

        primary_period = periods[0] if periods else 'daily'
        df = data_cache.get(primary_period)

        if df is None:
            logger.error("No data to run Alpha Factory")
            return None

        # 准备DataFrame（添加future_return）
        if 'future_return' not in df.columns:
            df = df.with_columns([
                (pl.col('close').shift(-self.holding_period if hasattr(self, 'holding_period') else 20) /
                 pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
            ])

        # Step 2: 转换为Pandas MultiIndex用于Alpha生成
        raw_factors = self._get_factor_list(df)
        pdf = df.select(['date', 'symbol_index'] + raw_factors + ['future_return']).to_pandas()
        pdf['date'] = pd.to_datetime(pdf['date'])
        pdf = pdf.set_index(['date', 'symbol_index']).sort_index()

        factor_df = pdf[raw_factors]
        ret = pdf['future_return']

        # Step 3: 生成候选Alpha
        self.state_manager.update_progress(20, "Generating alphas...")
        logger.info(f"Generating candidate alphas from {len(raw_factors)} factors")

        alpha_gen = AlphaGenerator()
        candidates = alpha_gen.generate(factor_df, n_candidates=50)

        # Step 4: 预审计（初步筛选）
        self.state_manager.update_progress(40, "Pre-auditing alphas...")
        logger.info(f"Pre-auditing {len(candidates)} candidates")

        pre_audited = []
        for alpha in candidates:
            if alpha_pre_audit(alpha, ret):
                pre_audited.append(alpha)

        logger.info(f"{len(pre_audited)} alphas passed pre-audit")

        if not pre_audited:
            logger.warning("No alphas passed pre-audit!")
            return None

        # Step 5: WalkForward中选择Alpha（真正的审计）
        self.state_manager.update_progress(60, "WalkForward alpha selection...")
        logger.info(f"Running WalkForward selection on {len(pre_audited)} alphas")

        selected_alphas = self.walkforward.run_alpha_selection(pre_audited, ret, max_selected=10)

        if not selected_alphas:
            logger.warning("No alphas selected from WalkForward!")
            return None

        # Step 6: 组合Alpha
        self.state_manager.update_progress(80, "Combining alphas...")
        logger.info("Combining selected alphas")

        final_alpha = combine_alphas(selected_alphas, ret, method='ic')

        if final_alpha is None:
            logger.warning("Failed to combine alphas!")
            return None

        # Step 7: 评估最终Alpha并输出
        self.state_manager.update_progress(90, "Evaluating final alpha...")

        # 计算最终Alpha的IC
        common_idx = final_alpha.index.intersection(ret.index)
        final_aligned = final_alpha.loc[common_idx]
        ret_aligned = ret.loc[common_idx]

        final_ic = final_aligned.corr(ret_aligned)
        ic_series = final_aligned.groupby(level=0).corr(ret_aligned)

        final_ir = ic_series.mean() / (ic_series.std() + 1e-8)
        final_pos = (ic_series > 0).mean()

        logger.info(f"Final alpha: IC={final_ic:.4f}, IR={final_ir:.4f}, PosRate={final_pos:.1%}")

        # Step 8: 输出Alpha并完成
        self.state_manager.update_progress(100, "Outputting alpha...")

        # 保存Alpha
        alpha_output = pd.DataFrame({
            'alpha_score': final_alpha
        }).reset_index()

        # 转换为pandas后保存
        output_path = self.output_engine.export_alpha_scores(
            pl.from_pandas(alpha_output),
            period=primary_period
        )

        logger.info(f"Alpha saved to {output_path}")

        self.state_manager.complete_training()

        return {
            'final_alpha': final_alpha,
            'selected_alphas': selected_alphas,
            'ic': final_ic,
            'ir': final_ir,
            'pos_rate': final_pos,
            'output_path': output_path
        }
    
    def _compute_ic_fast(self, df: pl.DataFrame, label_col: str = 'future_return') -> list:
        """
        工业级快速IC计算（向量化）

        Args:
            df: 数据
            label_col: 标签列

        Returns:
            list: (column_name, ic_value) 元组列表
        """
        cols = [c for c in df.columns if c not in ["date", "symbol_index", "symbol", "stock_code", label_col]]
        
        result = []
        for col in cols:
            try:
                ic_df = df.filter(pl.col(label_col).is_not_null() & pl.col(col).is_not_null())
                if len(ic_df) < 100:
                    result.append((col, 0.0))
                    continue
                    
                daily_ic = (
                    ic_df
                    .group_by("date")
                    .agg(pl.corr(pl.col(col), pl.col(label_col)).alias("ic"))
                )
                
                if len(daily_ic) == 0:
                    result.append((col, 0.0))
                    continue
                    
                mean_ic = daily_ic.select(pl.col("ic").mean()).item()
                if mean_ic is None or str(mean_ic) == 'nan':
                    result.append((col, 0.0))
                else:
                    result.append((col, float(mean_ic)))
            except Exception as e:
                result.append((col, 0.0))
        
        return result

    def run_alpha_factory_multi(self, periods: List[str] = None, years: List[int] = None):
        """
        多周期Alpha工厂模式（工业级优化版）：
        daily + min60 → MultiFreqFeatureBuilder(精简) → IC筛选 → Alpha生成 → 两阶段WF → 组合

        核心优化流程（按工业级方案）：
        1. 加载多周期数据
        2. 60min特征压缩（只保留trend/std/pos）
        3. IC计算（快速向量化）
        4. 特征预筛选（筛掉80%）
        5. Alpha生成（小规模）
        6. 两阶段WalkForward
        7. 输出

        Args:
            periods: 周期列表
            years: 年份列表
        """
        logger.info("=" * 80)
        logger.info("Starting Multi-Frequency Alpha Factory (v3 - Industrial)")
        logger.info("Core: 60min → Daily aggregation with feature compression")
        logger.info("Optimizations: IC filtering + Two-stage WalkForward")
        logger.info("=" * 80)

        if periods is None:
            periods = self.periods

        # Step 1: 加载多周期CS数据
        self.state_manager.update_status(TrainState.LOADING)
        self.state_manager.update_progress(10, "Loading multi-frequency CS data...")

        daily_pl = self.loader._load_single_period('daily', years=years)
        min60_pl = self.loader._load_single_period('min60', years=years)

        if daily_pl is None or min60_pl is None:
            logger.error("Need both daily and min60 CS data")
            return None

        logger.info(f"Daily CS loaded: {len(daily_pl)} records")
        logger.info(f"Min60 CS loaded: {len(min60_pl)} records")

        # Step 2: 多周期特征融合（精简版：只保留trend/std/pos）
        self.state_manager.update_progress(20, "MultiFreqFeatureBuilder: 60min → Daily (compressed)...")
        logger.info("=" * 60)
        logger.info("Step 2: MultiFreqFeatureBuilder.transform() [COMPRESSED]")
        logger.info("Only keeping: trend, std, pos (removing redundant: mean/max/min/last)")
        logger.info("=" * 60)

        daily_enhanced = self.multi_freq_builder.transform(daily_pl, min60_pl)

        if daily_enhanced is None or len(daily_enhanced) == 0:
            logger.error("MultiFreqFeatureBuilder failed")
            return None

        logger.info(f"Enhanced daily data shape: {daily_enhanced.shape}")

        # Step 3: 确保有future_return
        if 'future_return' not in daily_enhanced.columns and 'close' in daily_enhanced.columns:
            logger.warning("future_return not found, computing from close")
            daily_enhanced = daily_enhanced.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
            ])

        # Step 4: IC计算 + 特征预筛选（关键优化！）
        self.state_manager.update_progress(35, "IC computing and feature filtering...")
        logger.info("=" * 60)
        logger.info("Step 4: IC Computing + Feature Filtering")
        logger.info("=" * 60)

        feature_cols = [col for col in daily_enhanced.columns if col not in 
                       ['date', 'symbol_index', 'symbol', 'stock_code', 'close', 'open', 'high', 'low', 'volume', 'amount', 'future_return']]
        logger.info(f"Before filtering: {len(feature_cols)} features")

        # IC计算
        ic_results = self._compute_ic_fast(daily_enhanced)
        
        # 调试：显示IC值分布
        if ic_results:
            ic_values = [abs(ic) for _, ic in ic_results]
            ic_values.sort(reverse=True)
            logger.info(f"Top 10 IC values: {ic_values[:10]}")
        
        # 筛选：只保留IC绝对值>0.003的特征（放宽阈值）
        ic_threshold = 0.003
        selected_features = [col for col, ic in ic_results if abs(ic) > ic_threshold]
        logger.info(f"After filtering (IC > {ic_threshold}): {len(selected_features)} features")

        if len(selected_features) == 0:
            logger.warning("No features passed IC filter! Relaxing threshold")
            selected_features = [col for col, ic in ic_results if abs(ic) > 0.001]
            logger.info(f"After relaxed filtering: {len(selected_features)} features")

        if len(selected_features) == 0:
            logger.warning("No features passed IC filter! Using all features for alpha generation")
            selected_features = [col for col, ic in ic_results]
            logger.info(f"Using all {len(selected_features)} features")

        # 只保留筛选后的特征（去重）
        base_cols = {'date', 'symbol_index', 'close', 'future_return'}
        keep_cols = list(base_cols) + [col for col in selected_features if col not in base_cols]
        daily_filtered = daily_enhanced.select(keep_cols)

        # Step 5: 生成候选Alpha（小规模）
        self.state_manager.update_progress(50, "Generating alpha candidates (small scale)...")
        logger.info("=" * 60)
        logger.info("Step 5: Alpha Generation (Small Scale)")
        logger.info("=" * 60)

        alpha_gen = AlphaGenerator()
        candidates = alpha_gen.generate_multi(
            daily_filtered,
            None,
            n_candidates=40,  # 减少候选数量
            cross_ratio=0.2
        )

        logger.info(f"Generated {len(candidates)} alpha candidates")

        if not candidates:
            logger.warning("No alpha candidates generated")
            return None

        # Step 6: 预审计
        self.state_manager.update_progress(60, "Pre-auditing alphas...")
        logger.info(f"Pre-auditing {len(candidates)} candidates")

        pre_audited = []
        for alpha in candidates:
            if alpha_pre_audit(alpha, daily_filtered):
                pre_audited.append(alpha)

        logger.info(f"{len(pre_audited)} alphas passed pre-audit")

        if not pre_audited:
            logger.warning("No alphas passed pre-audit!")
            return None

        # Step 7: 两阶段WalkForward
        self.state_manager.update_progress(70, "Two-stage WalkForward auditing...")
        logger.info("=" * 60)
        logger.info("Step 7: Two-stage WalkForward")
        logger.info("=" * 60)

        # 第一阶段：快速筛选（宽松阈值）
        stage1_selected = self.walkforward.run_alpha_selection(
            pre_audited, daily_filtered,
            max_selected=15,
            min_ic=0.003,
            min_ir=0.05
        )

        logger.info(f"Stage 1 (fast filter): {len(stage1_selected)} alphas selected")

        if not stage1_selected:
            logger.warning("No alphas passed Stage 1!")
            return None

        # 第二阶段：严格验证（收紧阈值）
        stage2_selected = self.walkforward.run_alpha_selection(
            stage1_selected, daily_filtered,
            max_selected=8,
            min_ic=0.008,
            min_ir=0.1
        )

        logger.info(f"Stage 2 (strict): {len(stage2_selected)} alphas selected")

        if not stage2_selected:
            logger.warning("No alphas passed Stage 2!")
            return None

        selected_alphas = stage2_selected

        # Step 8: 组合Alpha
        self.state_manager.update_progress(85, "Combining selected alphas...")
        logger.info("Combining selected alphas")

        final_alpha = combine_multi(selected_alphas, daily_filtered, method='ic')

        if final_alpha is None:
            logger.warning("Failed to combine alphas!")
            return None

        # Step 9: 评估最终Alpha (纯Polars)
        self.state_manager.update_progress(95, "Evaluating final alpha...")

        if isinstance(final_alpha, pl.Series):
            alpha_df = pl.DataFrame({
                'date': daily_filtered['date'],
                'symbol_index': daily_filtered['symbol_index'],
                'alpha': final_alpha,
                'future_return': daily_filtered['future_return']
            }).drop_nulls()

            ic_df = alpha_df.group_by('date').agg(
                pl.corr('alpha', 'future_return').alias('ic')
            )

            final_ic = ic_df['ic'].mean()
            final_ir = ic_df['ic'].mean() / (ic_df['ic'].std() + 1e-8)
            final_pos = (ic_df['ic'] > 0).mean()
        else:
            final_ic = 0.0
            final_ir = 0.0
            final_pos = 0.0

        logger.info("=" * 60)
        logger.info(f"FINAL ALPHA PERFORMANCE:")
        logger.info(f"  IC = {final_ic:.4f}")
        logger.info(f"  IR = {final_ir:.4f}")
        logger.info(f"  Positive Rate = {final_pos:.1%}")
        logger.info("=" * 60)

        # Step 9: 输出结果 (纯Polars)
        if isinstance(final_alpha, pl.Series):
            alpha_output = pl.DataFrame({
                'date': daily_enhanced['date'],
                'symbol_index': daily_enhanced['symbol_index'],
                'alpha_score': final_alpha
            })
        else:
            alpha_output = pl.DataFrame({
                'alpha_score': final_alpha
            })

        output_path = self.output_engine.export_alpha_scores(
            alpha_output,
            period='daily',
            filename='alpha_scores_daily_multi_freq_polars.parquet'
        )

        logger.info(f"Multi-frequency alpha v2 saved to {output_path}")

        self.state_manager.complete_training()

        logger.info("=" * 80)
        logger.info("Multi-Frequency Alpha Factory v2 completed!")
        logger.info("=" * 80)

        return {
            'final_alpha': final_alpha,
            'selected_alphas': selected_alphas,
            'ic': final_ic,
            'ir': final_ir,
            'pos_rate': final_pos,
            'output_path': output_path
        }

    def run_alpha_factory_enhanced(self, periods: List[str] = None, years: List[int] = None):
        """
        增强版多周期Alpha工厂：新增Regime识别 + 动态因子权重 + 信号增强
        完整流程：MultiFreq → Alpha Factory → Regime → Dynamic Weight → Signal Enhancer → TopN
        """
        logger.info("=" * 80)
        logger.info("Starting ENHANCED Multi-Frequency Alpha Factory")
        logger.info("New features: Regime + Dynamic Weight + Signal Enhancer")
        logger.info("=" * 80)

        # 第一步：先运行基础的多周期Alpha工厂
        base_results = self.run_alpha_factory_multi(periods=periods, years=years)

        if base_results is None:
            logger.error("Base alpha factory failed")
            return None

        # 加载alpha输出和原始数据
        logger.info("Loading alpha and data for Regime enhancement...")
        alpha_path = base_results['output_path']
        alpha_df = pl.read_parquet(alpha_path)
        daily_pl = self.loader._load_single_period('daily', years=years)

        # 准备用于regime的完整数据
        logger.info("Preparing data for Regime Engine...")

        # 合并数据
        df_regime = alpha_df.join(daily_pl, on=['date', 'symbol_index'], how='left')

        # 确保有future_return
        if 'future_return' not in df_regime.columns and 'close' in df_regime.columns:
            df_regime = df_regime.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
            ])

        # === Regime Engine ===
        logger.info("Running Regime Engine...")
        regime_engine = RegimeEngine()
        # RegimeEngine计算需要label列，这里使用future_return
        df_for_regime = df_regime.rename({'future_return': 'label'})
        regime_df = regime_engine.compute_regime(df_for_regime)

        # 显示regime分布
        regime_dist = df_regime.join(regime_df, on='date', how='left')['regime'].value_counts()
        logger.info(f"Regime distribution:\n{regime_dist}")

        # === Dynamic Weight Engine ===
        logger.info("Running Dynamic Weight Engine...")
        factor_groups = {
            "trend": ["zl1", "zl2", "zl3", "adx", "ma5", "ma10", "ma20"],
            "mean_revert": ["lb", "ub", "bb", "rsi1", "rsi2", "rsi3"],
            "vol": ["band_width", "vol", "mavol35"]
        }

        dyn_engine = DynamicWeightEngine(factor_groups)
        # 首先确保df_regime包含基础因子列
        df_dyn = df_regime.join(daily_pl, on=['date', 'symbol_index'], how='left')
        df_dyn = dyn_engine.apply(df_dyn, regime_df)

        # === Signal Enhancer ===
        logger.info("Running Signal Enhancer...")
        enhancer = SignalEnhancer()
        df_enhanced = enhancer.enhance(df_dyn)

        # === 输出TopN ===
        logger.info("Filtering and outputting TopN...")
        topn = (
            df_enhanced.filter(pl.col("rank") <= 20)
            .sort(["date", "rank"])
        )

        # 保存增强版结果
        enhanced_output_path = "storage/models/output/daily/alpha/alpha_scores_enhanced_topn.parquet"
        topn.write_parquet(enhanced_output_path)
        logger.info(f"Enhanced TopN saved to {enhanced_output_path}")

        # === 输出每日信号概览 ===
        # 只取最近的几天，输出示例
        last_dates = topn['date'].unique().sort()[-5:]
        for d in last_dates:
            day_df = topn.filter(pl.col('date') == d)
            regime_for_day = regime_df.filter(pl.col('date') == d)
            if len(regime_for_day) > 0:
                regime = regime_for_day['regime'][0]
                logger.info(f"Date: {d}, Regime: {regime}")
                logger.info("Top20 (first 5):")
                for row in day_df.head(5).iter_rows(named=True):
                    logger.info(f"  Rank {row['rank']}: SymbolIndex {row['symbol_index']}, Score: {row['alpha_dyn']:.4f}, Z-score: {row['zscore']:.4f}, Signal: {row['signal']}")

        logger.info("=" * 80)
        logger.info("Enhanced Alpha Factory completed!")
        logger.info("=" * 80)

        return {
            'base_results': base_results,
            'topn_output': enhanced_output_path,
            'regime_df': regime_df,
            'enhanced_df': df_enhanced
        }

    def run_alpha_factory_event(self, years: List[int] = None) -> Dict[str, Any]:
        """
        事件驱动Alpha Factory（自动进化版）：

        核心流程：
        1. Event Engine → 生成事件因子
        2. Alpha Generator → 自动生成结构化组合
        3. IC Engine Matrix → 矩阵级并行IC计算
        4. Alpha Audit → 防过拟合检测
        5. Alpha Selector → 去重+稳定性选择

        所有操作全Polars向量化，无Python循环！

        使用方式：
            th.run(mode='alpha_factory')
            th.run_alpha_factory_event(years=[2023, 2024, 2025])

        Args:
            years: 训练年份列表

        Returns:
            Dict: 包含IC结果和选中Alpha的字典
        """
        import gc

        logger.info("=" * 80)
        logger.info("Event-Driven Alpha Factory (Auto Evolution)")
        logger.info("=" * 80)

        if years is None:
            years = [2024, 2025]

        logger.info(f"Training years: {years}")

        # === 1. 加载数据 ===
        logger.info("\nStep 1/5: Loading data...")
        df = self.loader._load_single_period('daily', years=years)

        if df is None:
            logger.error("Failed to load data")
            return None

        logger.info(f"Loaded {df.height:,} records")

        # 添加label列
        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])

        # === 2. Event Engine ===
        logger.info("\nStep 2/5: Generating events...")
        event_engine = EventEngineV2()
        df = event_engine.generate(df)

        event_summary = event_engine.get_event_summary(df)
        logger.info(f"Generated {len(event_engine.get_event_list())} event factors")

        # === 3. Alpha Generator ===
        logger.info("\nStep 3/5: Generating alpha combinations...")
        alpha_gen = EventAlphaGenerator()
        df = alpha_gen.generate(df)

        alpha_summary = alpha_gen.get_alpha_summary(df)
        logger.info(f"Generated {alpha_summary['total_alphas']} alpha combinations")

        # === 4. IC Engine Matrix ===
        logger.info("\nStep 4/5: Computing IC (matrix parallel)...")
        ic_engine = ICEngineMatrix()
        ic_df = ic_engine.compute(df)

        if ic_df.is_empty():
            logger.error("No valid alpha found")
            return None

        logger.info(f"IC Report:\n{ic_engine.get_report(ic_df=ic_df)}")

        # === 5. Alpha Audit ===
        logger.info("\nStep 5/5: Auditing alphas...")
        auditor = AlphaAudit()
        ic_df = auditor.filter(ic_df)

        logger.info(f"After audit: {ic_df.height} alphas passed")

        # === 6. Alpha Selector ===
        selector = AlphaSelector()
        final = selector.select(ic_df, top_k=20)

        logger.info(f"\n{selector.get_selection_report(final)}")

        # === 保存结果 ===
        output_path = f"storage/models/output/daily/alpha/event_alpha_factory_{'_'.join(map(str, years))}.parquet"
        final.write_parquet(output_path)
        logger.info(f"\n✅ Results saved to {output_path}")

        # 内存清理
        del df, ic_df
        gc.collect()

        logger.info("\n" + "=" * 80)
        logger.info("Event-Driven Alpha Factory completed!")
        logger.info("=" * 80)

        return {
            'ic_results': final,
            'n_alphas_generated': alpha_summary['total_alphas'],
            'n_alphas_selected': final.height,
            'output_path': output_path,
            'years': years
        }

    def run_alpha_combo(self, years: List[int] = None) -> Dict[str, Any]:
        """
        Alpha组合优化模式（工业级方案）：
        
        完整流程：
        1. Event Engine → 生成事件因子
        2. Alpha Generator → 自动生成结构化组合（含事件衰减）
        3. IC Engine Matrix → 矩阵级并行IC计算
        4. Alpha Audit → 宽松筛选
        5. Alpha Combiner → 组合优化（选TopK + 去相关 + 权重分配）
        6. Risk Manager → 风险控制（标准化 + 截断）
        7. 输出最终信号

        使用方式：
            th.run(mode='combo')
            th.run_alpha_combo(years=[2024, 2025])

        Args:
            years: 训练年份列表

        Returns:
            Dict: 包含最终Alpha性能和权重信息
        """
        import gc

        dbg = DebugDashboard()
        dbg.step("Init")

        logger.info("=" * 80)
        logger.info("Alpha Combo Mode (Industrial Grade)")
        logger.info("=" * 80)

        if years is None:
            years = [2024, 2025]

        logger.info(f"Training years: {years}")

        # === 1. 加载数据 ===
        dbg.step("Load Data")
        dbg.memory_usage()
        df = self.loader._load_single_period('daily', years=years)

        if df is None:
            logger.error("Failed to load data")
            return None

        dbg.df_info(df, "After Load")
        dbg.data_dates_info(df)

        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])

        # === 2. Event Engine ===
        dbg.step("Event Generation")
        event_engine = EventEngineV2()
        df = event_engine.generate(df)

        logger.info(f"Generated {len(event_engine.get_event_list())} event factors")
        dbg.df_info(df, "After Event Gen")

        # === 2.5 Event Audit (关键！事件先做IC筛选) ===
        dbg.step("Event Audit")
        event_audit = EventAudit(min_ic_mean=0.003, min_pos_rate=0.52)
        all_events = event_engine.get_event_list()
        event_result = event_audit.filter_events(df, all_events)
        valid_events = event_result['valid_events']
        
        logger.info(f"\n{event_audit.get_event_report(event_result['ic_stats'])}")
        logger.info(f"Valid events for alpha generation: {len(valid_events)}")
        dbg.df_info(df, "After Event Audit")

        # === 3. Alpha Generator (只用有效事件) ===
        dbg.step("Alpha Generation")
        alpha_gen = EventAlphaGenerator()
        df = alpha_gen.generate(df, valid_events=valid_events)

        alpha_summary = alpha_gen.get_alpha_summary(df)
        logger.info(f"Generated {alpha_summary['total_alphas']} alpha combinations")
        dbg.df_info(df, "After Alpha Gen")
        dbg.checkpoint("Alpha Gen Done")

        # === 4. IC Engine Matrix ===
        dbg.step("IC Evaluation")
        ic_engine = ICEngineMatrix()
        ic_df = ic_engine.compute(df)

        if ic_df.is_empty():
            logger.error("No valid alpha found")
            return None

        dbg.ic_info(ic_df, "IC Stats")
        logger.info(f"IC Report:\n{ic_engine.get_report(ic_df=ic_df)}")

        # === 5. Alpha Audit (宽松筛选) ===
        dbg.step("Alpha Audit (Loose)")
        auditor = AlphaAudit()
        loose_filtered = auditor.filter_loose(ic_df, top_k=100)

        logger.info(f"After loose filter: {loose_filtered.height} alphas")
        dbg.ic_info(loose_filtered, "After Loose Filter")

        # === 6. Alpha Combiner (组合优化 - 更严格阈值) ===
        dbg.step("Alpha Combination")
        combiner = AlphaCombiner(max_corr=0.5, top_k=30, min_ic_ir=0.1)

        selected = combiner.select_alpha(loose_filtered)
        cols = selected["alpha"].to_list()

        corr = combiner.compute_corr(df, cols)
        dbg.corr_info(corr, "Correlation Matrix")

        final_cols = combiner.prune(cols, corr)
        dbg.combo_info(len(cols), len(final_cols), "After Prune")

        weights = combiner.compute_weights(loose_filtered, final_cols)
        df, weight_map = combiner.combine(df, weights)
        dbg.checkpoint("Combo Done")

        # === 7. Risk Manager (风险控制) ===
        dbg.step("Risk Control")
        risk_mgr = RiskManager(clip_min=-3, clip_max=3)
        df, risk_stats = risk_mgr.apply_with_stats(df, "alpha_combo")

        # === 评估最终结果 ===
        dbg.step("Final Evaluation")
        ic_by_date = (
            df.group_by("date")
            .agg([pl.corr("alpha_final", "label").alias("ic")])
            .filter(pl.col("ic").is_not_nan())
        )

        if ic_by_date.height > 0:
            final_ic_mean = ic_by_date.select(pl.col("ic").mean()).item()
            final_ic_std = ic_by_date.select(pl.col("ic").std()).item()
            final_ic_ir = final_ic_mean / (final_ic_std + 1e-8)
            final_pos_rate = ic_by_date.select((pl.col("ic") > 0).mean()).item()

            logger.info(f"\n✅ Final Alpha Performance:")
            logger.info(f"  - IC均值: {final_ic_mean:.4f}")
            logger.info(f"  - IC_IR: {final_ic_ir:.4f}")
            logger.info(f"  - 正率: {final_pos_rate:.1%}")
            logger.info(f"  - 有效天数: {ic_by_date.height}")
        else:
            final_ic_mean = 0.0
            final_ic_ir = 0.0
            final_pos_rate = 0.0

        # === 保存结果 ===
        dbg.step("Save Results")
        output_path = f"storage/models/output/daily/alpha/event_alpha_combo_{'_'.join(map(str, years))}.parquet"
        df.write_parquet(output_path)
        logger.info(f"\n✅ Results saved to {output_path}")

        weights_path = f"storage/models/output/daily/alpha/event_alpha_combo_weights_{'_'.join(map(str, years))}.parquet"
        weights.write_parquet(weights_path)
        logger.info(f"✅ Weights saved to {weights_path}")

        del df, ic_df
        gc.collect()

        summary = dbg.summary()

        logger.info("\n" + "=" * 80)
        logger.info("Alpha Combo mode completed!")
        logger.info("=" * 80)

        return {
            'final_ic_mean': final_ic_mean,
            'final_ic_ir': final_ic_ir,
            'final_pos_rate': final_pos_rate,
            'weights': weights,
            'weight_map': weight_map,
            'n_alphas_combined': weights.height,
            'output_path': output_path,
            'weights_path': weights_path,
            'years': years,
            'timing_summary': summary
        }

    def run_semantic_alpha(self, years: List[int] = None) -> Dict[str, Any]:
        """
        语义驱动Alpha模式（模板驱动 + 有意义组合）：

        完整流程：
        1. 加载数据
        2. 事件注册（自定义事件）
        3. 语义模板生成Alpha
        4. IC计算
        5. 语义过滤
        6. 组合优化
        7. 风险控制
        8. 输出

        使用方式：
            th.run(mode='semantic_alpha')
            th.run_semantic_alpha(years=[2024, 2025])

        Args:
            years: 训练年份列表

        Returns:
            Dict: 包含最终Alpha性能和权重信息
        """
        import gc

        dbg = DebugDashboard()
        dbg.step("Init")

        logger.info("=" * 80)
        logger.info("Semantic Alpha Mode (Template-Driven)")
        logger.info("=" * 80)

        if years is None:
            years = [2024, 2025]

        logger.info(f"Training years: {years}")

        # === 1. 加载数据 ===
        dbg.step("Load Data")
        df = self.loader._load_single_period('daily', years=years)

        if df is None:
            logger.error("Failed to load data")
            return None

        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])

        # === 2. 事件注册（自定义事件）===
        dbg.step("Event Registry")
        reg = EventRegistry()

        # 注册趋势类事件
        reg.register_group('trend', {
            'ev_trend_start': (
                (pl.col('ma5') > pl.col('ma20')) &
                (pl.col('ma5').shift(1) <= pl.col('ma20').shift(1))
            ).cast(pl.Int8),
            'ev_trend_continue': (pl.col('ma5') > pl.col('ma20')).cast(pl.Int8),
            'ev_trend_strong': ((pl.col('ma5') > pl.col('ma20')) & (pl.col('adx') > 25)).cast(pl.Int8),
        })

        # 注册反转类事件
        reg.register_group('reversion', {
            'ev_rsi_oversold': (pl.col('rsi1') < 30).cast(pl.Int8),
            'ev_rsi_overbought': (pl.col('rsi1') > 70).cast(pl.Int8),
            'ev_cci_low': (pl.col('cci') < -100).cast(pl.Int8),
            'ev_cci_high': (pl.col('cci') > 100).cast(pl.Int8),
            'ev_band_low': (pl.col('close') < pl.col('lb')).cast(pl.Int8),
            'ev_band_high': (pl.col('close') > pl.col('ub')).cast(pl.Int8),
        })

        # 注册突破类事件
        reg.register_group('breakout', {
            'ev_break': (pl.col('close') > pl.col('close').rolling_max(20)).cast(pl.Int8),
            'ev_break_down': (pl.col('close') < pl.col('close').rolling_min(20)).cast(pl.Int8),
            'ev_break_volume': ((pl.col('close') > pl.col('close').rolling_max(20)) & 
                               (pl.col('volume') > pl.col('volume').rolling_mean(20) * 1.5)).cast(pl.Int8),
        })

        # 注册动量类事件
        reg.register_group('momentum', {
            'ev_mom_up': (pl.col('zl3') > pl.col('zl3').shift(5)).cast(pl.Int8),
            'ev_mom_down': (pl.col('zl3') < pl.col('zl3').shift(5)).cast(pl.Int8),
        })

        # 构建事件
        df = reg.build(df)
        logger.info(f"Registered {len(reg)} custom events")
        dbg.df_info(df, "After Event Registry")

        # === 3. 语义模板生成Alpha ===
        dbg.step("Semantic Alpha Generation")
        semantic_gen = AlphaSemanticGenerator()
        df = semantic_gen.generate(df)

        alpha_list = semantic_gen.get_alpha_list(df)
        logger.info(f"Generated {len(alpha_list)} semantic alphas")
        dbg.df_info(df, "After Semantic Generation")

        # === 4. IC计算 ===
        dbg.step("IC Evaluation")
        ic_engine = ICEngineMatrix()
        ic_df = ic_engine.compute(df)

        if ic_df.is_empty():
            logger.error("No valid alpha found")
            return None

        dbg.ic_info(ic_df, "IC Stats")

        # === 5. 语义过滤 ===
        dbg.step("Semantic Filter")
        semantic_filter = AlphaSemanticFilter({
            'min_ic_mean': 0.003,
            'min_pos_rate': 0.52,
            'min_ic_ir': 0.1
        })
        filtered = semantic_filter.filter(ic_df)
        logger.info(f"After semantic filter: {filtered.height} alphas")
        dbg.ic_info(filtered, "After Semantic Filter")

        # === 6. 组合优化 ===
        dbg.step("Alpha Combination")
        combiner = AlphaCombiner(max_corr=0.5, top_k=20)
        df, weights, weight_map = combiner.execute(df, filtered)

        # === 7. 风险控制 ===
        dbg.step("Risk Control")
        risk_mgr = RiskManager(clip_min=-3, clip_max=3)
        df, _ = risk_mgr.apply_with_stats(df, "alpha_combo")

        # === 评估最终结果 ===
        dbg.step("Final Evaluation")
        ic_by_date = (
            df.group_by("date")
            .agg([pl.corr("alpha_final", "label").alias("ic")])
            .filter(pl.col("ic").is_not_nan())
        )

        if ic_by_date.height > 0:
            final_ic_mean = ic_by_date.select(pl.col("ic").mean()).item()
            final_ic_std = ic_by_date.select(pl.col("ic").std()).item()
            final_ic_ir = final_ic_mean / (final_ic_std + 1e-8)
            final_pos_rate = ic_by_date.select((pl.col("ic") > 0).mean()).item()

            logger.info(f"\n✅ Final Semantic Alpha Performance:")
            logger.info(f"  - IC均值: {final_ic_mean:.4f}")
            logger.info(f"  - IC_IR: {final_ic_ir:.4f}")
            logger.info(f"  - 正率: {final_pos_rate:.1%}")
        else:
            final_ic_mean = 0.0
            final_ic_ir = 0.0
            final_pos_rate = 0.0

        # === 保存结果 ===
        output_path = f"storage/models/output/daily/alpha/semantic_alpha_{'_'.join(map(str, years))}.parquet"
        df.write_parquet(output_path)
        logger.info(f"\n✅ Results saved to {output_path}")

        del df, ic_df
        gc.collect()

        dbg.summary()

        logger.info("\n" + "=" * 80)
        logger.info("Semantic Alpha mode completed!")
        logger.info("=" * 80)

        return {
            'final_ic_mean': final_ic_mean,
            'final_ic_ir': final_ic_ir,
            'final_pos_rate': final_pos_rate,
            'weights': weights,
            'n_alphas_generated': len(alpha_list),
            'n_alphas_selected': weights.height,
            'output_path': output_path,
            'years': years
        }

    def run_event_mining(self, years: List[int] = None) -> Dict[str, Any]:
        """
        事件挖掘模式（自动发现有用的状态变化事件）：

        完整流程：
        1. 加载数据
        2. 状态编码（分位数、z-score、delta）
        3. 事件挖掘（自动生成候选事件）
        4. 事件评估（IC、触发频率、稳定性）
        5. 事件筛选（保留高质量事件）
        6. 输出事件库

        使用方式：
            th.run(mode='event_mining')
            th.run_event_mining(years=[2024, 2025])

        Args:
            years: 训练年份列表

        Returns:
            Dict: 包含事件评估结果和筛选后的事件列表
        """
        import gc

        dbg = DebugDashboard()
        dbg.step("Init")

        logger.info("=" * 80)
        logger.info("Event Mining Mode (Automatic Event Discovery)")
        logger.info("=" * 80)

        if years is None:
            years = [2024, 2025]

        logger.info(f"Training years: {years}")

        # === 1. 加载数据 ===
        dbg.step("Load Data")
        df = self.loader._load_single_period('daily', years=years)

        if df is None:
            logger.error("Failed to load data")
            return None

        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])

        # === 2. 状态编码 ===
        dbg.step("State Encoding")
        factor_cols = [c for c in df.columns if c.startswith('zl') or c.startswith('adx') or c.startswith('rsi') or c.startswith('cci') or c.startswith('macd')]
        state_encoder = StateEncoder()
        df = state_encoder.encode(df, factor_cols)
        logger.info(f"Encoded {len(factor_cols)} factors")
        dbg.df_info(df, "After State Encoding")

        # === 3. 事件挖掘 ===
        dbg.step("Event Mining")
        event_mining = EventMining()
        df = event_mining.generate(df, factor_cols)
        event_list = event_mining.get_event_list(df)
        logger.info(f"Generated {len(event_list)} candidate events")
        dbg.df_info(df, "After Event Mining")

        # === 4. 事件评估 ===
        dbg.step("Event Evaluation")
        evaluator = EventEvaluator()
        ev_df = evaluator.evaluate(df)

        if ev_df.is_empty():
            logger.error("No valid events found")
            return None

        logger.info(f"\n{evaluator.get_report(ev_df)}")

        # === 5. 事件筛选 ===
        dbg.step("Event Selection")
        selector = EventSelector({
            'min_ic_mean': 0.005,
            'min_pos_rate': 0.55,
            'min_count': 1000,
            'max_events': 30
        })
        selected_events = selector.select(ev_df)

        if selected_events.is_empty():
            logger.warning("No events passed selection criteria")
            return None

        logger.info(f"\n{selector.get_selection_summary(selected_events)}")
        selected_list = selector.get_selected_event_list(selected_events)
        logger.info(f"Selected events: {selected_list}")

        # === 6. 保存事件库 ===
        output_path = f"storage/models/output/daily/alpha/event_library_{'_'.join(map(str, years))}.parquet"
        selected_events.write_parquet(output_path)
        logger.info(f"\n✅ Event library saved to {output_path}")

        del df, ev_df
        gc.collect()

        dbg.summary()

        logger.info("\n" + "=" * 80)
        logger.info("Event Mining completed!")
        logger.info("=" * 80)

        return {
            'n_candidate_events': len(event_list),
            'n_selected_events': len(selected_list),
            'selected_events': selected_list,
            'event_stats': selected_events,
            'output_path': output_path,
            'years': years
        }

    def run_regime_adaptive(
        self,
        years: List[int] = None,
        train_range: str = None,
        test_range: str = None
    ) -> Dict[str, Any]:
        """
        Regime自适应模式（市场状态自动切换）：

        完整流程：
        1. 加载数据（支持训练/测试分割）
        2. 识别市场状态（Regime）
        3. 生成Alpha（事件驱动）
        4. 分Regime计算IC
        5. 按Regime选择Alpha
        6. 动态权重计算
        7. 风险控制
        8. 在测试集上评估

        三类市场状态：
        - TREND（趋势）: ADX > 25
        - RANGE（震荡）: 默认状态
        - HIGH_VOL（高波动）: 波动率高于20日均值

        使用方式：
            th.run(mode='regime_adaptive')
            th.run(mode='regime_adaptive', train_range="2023~2024", test_range="2025")
            th.run_regime_adaptive(years=[2024, 2025])

        Args:
            years: 训练年份列表
            train_range: 训练区间，如 "2023-01-01~2024-12-31" 或 "2023~2024"
            test_range: 测试区间，如 "2025-01-01~2025-12-31" 或 "2025"

        Returns:
            Dict: 包含最终Alpha性能和权重信息
        """
        import gc

        dbg = DebugDashboard()
        dbg.step("Init")

        logger.info("=" * 80)
        logger.info("Regime Adaptive Mode (Market State Auto-Switch)")
        logger.info("=" * 80)

        if train_range and test_range:
            logger.info(f"Train range: {train_range}")
            logger.info(f"Test range: {test_range}")
        elif years:
            logger.info(f"Training years: {years}")
        else:
            years = [2024, 2025]
            logger.info(f"Training years: {years}")

        # === 1. 加载数据（支持训练/测试分割）===
        dbg.step("Load Data")

        if train_range and test_range:
            # === 分割模式：训练集 + 测试集 ===
            df_train = self.loader._load_single_period('daily', years=None)

            # 解析train_range和test_range
            def parse_range(date_range):
                from datetime import date
                if date_range is None:
                    return None, None
                if '~' in date_range:
                    parts = date_range.split('~')
                    start = date(int(parts[0].strip()[:4]), 1, 1)
                    end = date(int(parts[1].strip()[:4]), 12, 31)
                    return start, end
                else:
                    # 单年份
                    year = int(date_range.strip()[:4])
                    return date(year, 1, 1), date(year, 12, 31)

            train_start, train_end = parse_range(train_range)
            test_start, test_end = parse_range(test_range)

            # 过滤训练集
            if train_start and train_end:
                df_train = df_train.filter(
                    (pl.col('date') >= train_start) & (pl.col('date') <= train_end)
                )

            # 过滤测试集
            df_test = self.loader._load_single_period('daily', years=None)
            if test_start and test_end:
                df_test = df_test.filter(
                    (pl.col('date') >= test_start) & (pl.col('date') <= test_end)
                )

            logger.info(f"Train set: {df_train.height} records")
            logger.info(f"Test set: {df_test.height} records")

            # 使用训练集进行训练
            df = df_train
        else:
            df = self.loader._load_single_period('daily', years=years)
            df_test = None
            if df is None:
                logger.error("Failed to load data")
                return None

        if df is None:
            logger.error("Failed to load data")
            return None

        if 'return_1d' not in df.columns and 'close' in df.columns:
            df = df.with_columns([
                (pl.col('close') / pl.col('close').shift(1).over('symbol_index') - 1).alias('return_1d')
            ])

        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])

        # === 为测试集添加label（如果存在）===
        if df_test is not None:
            if 'return_1d' not in df_test.columns and 'close' in df_test.columns:
                df_test = df_test.with_columns([
                    (pl.col('close') / pl.col('close').shift(1).over('symbol_index') - 1).alias('return_1d')
                ])

            if 'label' not in df_test.columns:
                if 'future_return' not in df_test.columns and 'close' in df_test.columns:
                    df_test = df_test.with_columns([
                        (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                        .over('symbol_index')
                        .alias('future_return')
                    ])
                df_test = df_test.with_columns([pl.col('future_return').alias('label')])

        # === 2. Regime识别 ===
        dbg.step("Regime Detection")
        regime_engine = RegimeEngine()
        regime_df = regime_engine.detect(df)
        df = df.join(regime_df, on="date")
        regime_engine.plot_regime(df)

        # === 3. 事件生成 ===
        dbg.step("Event Generation")
        event_engine = EventEngineV2()
        df = event_engine.generate(df)
        dbg.df_info(df, "After Event Generation")

        # === 4. Alpha生成 ===
        dbg.step("Alpha Generation")
        alpha_gen = EventAlphaGenerator()
        df = alpha_gen.generate(df)
        dbg.df_info(df, "After Alpha Generation")

        # === 5. 分Regime计算IC ===
        dbg.step("IC by Regime")
        ic_by_regime = ICByRegime()
        ic_df = ic_by_regime.compute(df, regime_df)

        if ic_df.is_empty():
            logger.error("No valid IC results")
            return None

        logger.info(f"\n{ic_by_regime.get_report(ic_df)}")

        # === 6. 按Regime选择Alpha ===
        dbg.step("Regime Alpha Selection")
        selector = RegimeSelector({
            'min_ic_mean': 0.008,
            'min_pos_rate': 0.52,
            'top_k_per_regime': 10
        })
        selected = selector.select(ic_df)

        if selected.is_empty():
            logger.warning("No alphas passed selection")
            return None

        logger.info(f"\n{selector.get_summary(selected)}")

        # === 7. 动态权重 ===
        dbg.step("Dynamic Weights")
        weight_mgr = RegimeWeight()
        weights = weight_mgr.build(df, selected)

        if not weights:
            logger.warning("No weights generated")
            return None

        logger.info(f"\n{weight_mgr.get_weight_summary(weights)}")

        # === 8. 应用权重 ===
        df = weight_mgr.apply_weights(df, weights)

        # === 9. 风险控制 ===
        dbg.step("Risk Control")
        risk_mgr = RiskManager(clip_min=-3, clip_max=3)
        df, _ = risk_mgr.apply_with_stats(df, "alpha_regime")

        # === 评估最终结果 ===
        dbg.step("Final Evaluation")

        # 如果有测试集，在测试集上评估
        if df_test is not None:
            logger.info("\n📊 Evaluating on test set...")

            # 在测试集上应用相同的处理流程
            df_test = event_engine.generate(df_test)
            df_test = alpha_gen.generate(df_test)
            df_test = weight_mgr.apply_weights(df_test, weights)
            df_test, _ = risk_mgr.apply_with_stats(df_test, "alpha_regime")

            eval_df = df_test
            eval_label = "Test Set Evaluation"
        else:
            eval_df = df
            eval_label = "Full Dataset Evaluation"

        ic_by_date = (
            eval_df.group_by("date")
            .agg([pl.corr("alpha_regime", "label").alias("ic")])
            .filter(pl.col("ic").is_not_nan())
        )

        final_ic_mean = ic_by_date.select(pl.col("ic").mean()).item()
        final_ic_std = ic_by_date.select(pl.col("ic").std()).item()
        final_ic_ir = final_ic_mean / (final_ic_std + 1e-8)
        final_pos_rate = ic_by_date.select((pl.col("ic") > 0).mean()).item()

        logger.info(f"\n✅ {eval_label}:")
        logger.info(f"  - IC均值: {final_ic_mean:.4f}")
        logger.info(f"  - IC_IR: {final_ic_ir:.4f}")
        logger.info(f"  - 正率: {final_pos_rate:.1%}")

        # === 保存结果 ===
        if train_range and test_range:
            output_path = f"storage/models/output/daily/alpha/regime_adaptive_{train_range}_vs_{test_range}.parquet"
        else:
            output_path = f"storage/models/output/daily/alpha/regime_adaptive_{'_'.join(map(str, years))}.parquet"

        eval_df.write_parquet(output_path)
        logger.info(f"\n✅ Results saved to {output_path}")

        # === 保存Regime统计 ===
        regime_counts = regime_engine.get_regime_stats(df)

        del df, df_test, ic_df
        gc.collect()

        dbg.summary()

        logger.info("\n" + "=" * 80)
        logger.info("Regime Adaptive mode completed!")
        logger.info("=" * 80)

        return {
            'final_ic_mean': final_ic_mean,
            'final_ic_ir': final_ic_ir,
            'final_pos_rate': final_pos_rate,
            'weights': weights,
            'regime_counts': regime_counts,
            'output_path': output_path,
            'train_range': train_range,
            'test_range': test_range
        }

    def run_alpha_factory_rolling(self, train_window: int = 3, test_window: int = 1, step_months: int = 6):
        """
        滚动窗口Alpha工厂模式（工业级推荐方案）：

        核心思想：
        - 不是"数据越多越好"，而是"用最相关的数据训练模型"
        - 市场是非平稳的，2013年的结构和2025年不同
        - 滚动窗口只用最近2-4年数据，避免历史数据污染

        配置：
        - train_window: 训练窗口年数（推荐2-4年）
        - test_window: 测试窗口年数（推荐6个月-1年）
        - step_months: 滚动步长月份（推荐3-6个月）

        示例：
        - 训练：2022-2024 → 测试：2025
        - 训练：2021-2023 → 测试：2024
        - 训练：2020-2022 → 测试：2023

        Args:
            train_window: 训练窗口年数
            test_window: 测试窗口年数
            step_months: 滚动步长月份
        """
        logger.info("=" * 80)
        logger.info("Starting Rolling Window Alpha Factory (Recommended)")
        logger.info("=" * 80)
        logger.info(f"Configuration: train_window={train_window}y, test_window={test_window}y, step={step_months}m")
        logger.info("=" * 80)

        # 确定年份范围（使用最近的数据）
        current_year = 2025
        start_year = current_year - train_window - test_window
        end_year = current_year

        years_to_load = list(range(start_year, end_year + 1))
        min60_years = [y for y in years_to_load if y >= 2022]  # min60数据从2022开始
        logger.info(f"Loading data for years: {years_to_load}")
        logger.info(f"Min60 data years: {min60_years}")

        # Step 1: 加载多周期CS数据
        self.state_manager.update_status(TrainState.LOADING)
        self.state_manager.update_progress(5, "Loading multi-frequency CS data...")

        daily_pl = self.loader._load_single_period('daily', years=years_to_load)
        min60_pl = self.loader._load_single_period('min60', years=min60_years)

        if daily_pl is None or min60_pl is None:
            logger.error("Need both daily and min60 CS data")
            return None

        logger.info(f"Daily CS loaded: {len(daily_pl)} records")
        logger.info(f"Min60 CS loaded: {len(min60_pl)} records")

        # Step 2: 多周期特征融合（精简版）
        self.state_manager.update_progress(15, "MultiFreqFeatureBuilder: 60min → Daily (compressed)...")
        logger.info("Step 2: MultiFreqFeatureBuilder.transform() [COMPRESSED]")

        daily_enhanced = self.multi_freq_builder.transform(daily_pl, min60_pl)

        if daily_enhanced is None or len(daily_enhanced) == 0:
            logger.error("MultiFreqFeatureBuilder failed")
            return None

        logger.info(f"Enhanced daily data shape: {daily_enhanced.shape}")

        # Step 3: 确保有future_return
        if 'future_return' not in daily_enhanced.columns and 'close' in daily_enhanced.columns:
            logger.warning("future_return not found, computing from close")
            daily_enhanced = daily_enhanced.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                .over('symbol_index')
                .alias('future_return')
            ])

        # Step 4: IC计算 + 特征预筛选
        self.state_manager.update_progress(25, "IC computing and feature filtering...")
        logger.info("Step 4: IC Computing + Feature Filtering")

        feature_cols = [col for col in daily_enhanced.columns if col not in 
                       ['date', 'symbol_index', 'symbol', 'stock_code', 'close', 'open', 'high', 'low', 'volume', 'amount', 'future_return']]
        logger.info(f"Before filtering: {len(feature_cols)} features")

        ic_results = self._compute_ic_fast(daily_enhanced)
        
        if ic_results:
            ic_values = [abs(ic) for _, ic in ic_results]
            ic_values.sort(reverse=True)
            logger.info(f"Top 10 IC values: {ic_values[:10]}")
        
        ic_threshold = 0.003
        selected_features = [col for col, ic in ic_results if abs(ic) > ic_threshold]
        logger.info(f"After filtering (IC > {ic_threshold}): {len(selected_features)} features")

        if len(selected_features) == 0:
            logger.warning("No features passed IC filter! Relaxing threshold")
            selected_features = [col for col, ic in ic_results if abs(ic) > 0.001]
            logger.info(f"After relaxed filtering: {len(selected_features)} features")

        if len(selected_features) == 0:
            logger.warning("No features passed IC filter! Using all features for alpha generation")
            selected_features = [col for col, ic in ic_results]
            logger.info(f"Using all {len(selected_features)} features")

        base_cols = {'date', 'symbol_index', 'close', 'future_return'}
        keep_cols = list(base_cols) + [col for col in selected_features if col not in base_cols]
        daily_filtered = daily_enhanced.select(keep_cols)

        # Step 5: Alpha生成（小规模）
        self.state_manager.update_progress(40, "Generating alpha candidates (small scale)...")
        logger.info("Step 5: Alpha Generation (Small Scale)")

        alpha_gen = AlphaGenerator()
        candidates = alpha_gen.generate_multi(
            daily_filtered,
            None,
            n_candidates=40,
            cross_ratio=0.2
        )

        logger.info(f"Generated {len(candidates)} alpha candidates")

        if not candidates:
            logger.warning("No alpha candidates generated")
            return None

        # Step 6: 预审计
        self.state_manager.update_progress(50, "Pre-auditing alphas...")
        logger.info(f"Pre-auditing {len(candidates)} candidates")

        pre_audited = []
        for alpha in candidates:
            if alpha_pre_audit(alpha, daily_filtered):
                pre_audited.append(alpha)

        logger.info(f"{len(pre_audited)} alphas passed pre-audit")

        if not pre_audited:
            logger.warning("No alphas passed pre-audit!")
            return None

        # Step 7: 两阶段WalkForward
        self.state_manager.update_progress(60, "Two-stage WalkForward auditing...")
        logger.info("Step 7: Two-stage WalkForward")

        stage1_selected = self.walkforward.run_alpha_selection(
            pre_audited, daily_filtered,
            max_selected=15,
            min_ic=0.003,
            min_ir=0.05
        )

        logger.info(f"Stage 1 (fast filter): {len(stage1_selected)} alphas selected")

        if not stage1_selected:
            logger.warning("No alphas passed Stage 1!")
            return None

        stage2_selected = self.walkforward.run_alpha_selection(
            stage1_selected, daily_filtered,
            max_selected=8,
            min_ic=0.008,
            min_ir=0.1
        )

        logger.info(f"Stage 2 (strict): {len(stage2_selected)} alphas selected")

        if not stage2_selected:
            logger.warning("No alphas passed Stage 2!")
            return None

        selected_alphas = stage2_selected

        # Step 8: 组合Alpha
        self.state_manager.update_progress(80, "Combining selected alphas...")
        logger.info("Combining selected alphas")

        final_alpha = combine_multi(selected_alphas, daily_filtered, method='ic')

        if final_alpha is None:
            logger.warning("Failed to combine alphas!")
            return None

        # Step 9: 评估最终Alpha
        self.state_manager.update_progress(90, "Evaluating final alpha...")

        if isinstance(final_alpha, pl.Series):
            alpha_df = pl.DataFrame({
                'date': daily_filtered['date'],
                'symbol_index': daily_filtered['symbol_index'],
                'alpha': final_alpha,
                'future_return': daily_filtered['future_return']
            }).drop_nulls()

            ic_df = alpha_df.group_by('date').agg(
                pl.corr('alpha', 'future_return').alias('ic')
            )

            final_ic = ic_df['ic'].mean()
            final_ir = ic_df['ic'].mean() / (ic_df['ic'].std() + 1e-8)
            final_pos = (ic_df['ic'] > 0).mean()
        else:
            final_ic = 0.0
            final_ir = 0.0
            final_pos = 0.0

        logger.info("=" * 60)
        logger.info(f"FINAL ALPHA PERFORMANCE (Rolling Window):")
        logger.info(f"  IC = {final_ic:.4f}")
        logger.info(f"  IR = {final_ir:.4f}")
        logger.info(f"  Positive Rate = {final_pos:.1%}")
        logger.info(f"  Train Window: {train_window} years")
        logger.info(f"  Test Window: {test_window} years")
        logger.info("=" * 60)

        # Step 10: 输出结果
        self.state_manager.update_progress(95, "Exporting alpha scores...")

        if isinstance(final_alpha, pl.Series):
            alpha_output = pl.DataFrame({
                'date': daily_filtered['date'],
                'symbol_index': daily_filtered['symbol_index'],
                'alpha_score': final_alpha
            })
        else:
            alpha_output = pl.DataFrame({
                'alpha_score': final_alpha
            })

        output_path = self.output_engine.export_alpha_scores(
            alpha_output,
            period='daily',
            filename=f'alpha_scores_daily_rolling_{train_window}y.parquet'
        )

        logger.info(f"Rolling window alpha saved to {output_path}")

        self.state_manager.complete_training()

        logger.info("=" * 80)
        logger.info("Rolling Window Alpha Factory completed!")
        logger.info("=" * 80)

        return {
            'final_alpha': final_alpha,
            'selected_alphas': selected_alphas,
            'ic': final_ic,
            'ir': final_ir,
            'pos_rate': final_pos,
            'output_path': output_path,
            'train_window': train_window,
            'test_window': test_window
        }

    def run_continuous_rank_ic(
        self,
        years: List[int] = None,
        train_range: str = None,
        test_range: str = None
    ) -> Dict[str, Any]:
        """
        连续信号 + Rank IC模式 - 优化后的IC系统

        核心改进:
        1. 0/1事件 → 连续信号强度
        2. 普通IC → Rank IC
        3. 强制横截面标准化
        4. 时间衰减
        """
        import gc

        dbg = DebugDashboard()
        dbg.step("Init")

        logger.info("=" * 80)
        logger.info("Continuous + Rank IC Mode (Optimized)")
        logger.info("=" * 80)

        if not years:
            years = [2024, 2025]

        # === 1. 加载数据 ===
        dbg.step("Load Data")
        df = self.loader._load_single_period('daily', years=years)

        if df is None:
            logger.error("Failed to load data")
            return None

        if 'return_1d' not in df.columns and 'close' in df.columns:
            df = df.with_columns([
                (pl.col('close') / pl.col('close').shift(1).over('symbol_index') - 1).alias('return_1d')
            ])

        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0).over('symbol_index').alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])

        # === 2. 连续事件生成 ===
        dbg.step("Continuous Event Generation")
        event_engine = EventEngineV3()
        df = event_engine.generate(df)
        dbg.df_info(df, "After Events")

        # === 3. Alpha生成（有语义）===
        dbg.step("Continuous Alpha Generation")
        alpha_gen = ContinuousAlphaGenerator()
        df = alpha_gen.generate(df)
        dbg.df_info(df, "After Alphas")

        # === 4. Rank IC计算 ===
        dbg.step("Rank IC Calculation")
        alpha_cols = [c for c in df.columns if c.startswith("a_")]

        ic_engine = ICEngineV4(use_rank_ic=True)
        ic_df = ic_engine.compute(df, alpha_cols)

        if ic_df.is_empty():
            logger.error("No valid IC results")
            return None

        logger.info(f"\n{ic_engine.get_report(ic_df)}")

        # === 5. Alpha选择（选Top 20）===
        selected = ic_df.sort("ic_mean", descending=True).head(20)

        if selected.height == 0:
            logger.warning("No alphas passed selection")
            return None

        logger.info(f"\nSelected {selected.height} alphas:")
        for row in selected.head(10).iter_rows(named=True):
            logger.info(f"  {row['alpha']}: IC={row['ic_mean']:.4f}, IR={row['ic_ir']:.4f}")

        # === 6. 组合Alpha（IC加权）===
        selected_alpha_cols = selected['alpha'].to_list()

        # 计算权重：归一化IC_IR
        selected = selected.with_columns([
            (pl.col('ic_ir') / pl.col('ic_ir').sum()).alias('weight')
        ])

        weight_dict = dict(zip(selected['alpha'].to_list(), selected['weight'].to_list()))

        exprs = []
        for alpha, weight in weight_dict.items():
            if alpha in df.columns:
                exprs.append(pl.col(alpha) * weight)

        df = df.with_columns([
            pl.sum_horizontal(exprs).alias('alpha_final')
        ])

        # === 7. 评估最终Alpha ===
        dbg.step("Final Alpha Evaluation")

        # 用Rank IC评估最终Alpha
        final_ic = ic_engine.compute_single_ic(df, 'alpha_final')
        final_ic_mean = final_ic['ic_mean'][0]
        final_ic_std = final_ic['ic_std'][0]
        final_ic_ir = final_ic['ic_ir'][0]
        final_pos_rate = final_ic['pos_rate'][0]

        logger.info("\n" + "=" * 80)
        logger.info("FINAL ALPHA PERFORMANCE (CONTINUOUS + RANK IC)")
        logger.info("=" * 80)
        logger.info(f"  IC Mean: {final_ic_mean:.4f}")
        logger.info(f"  IC IR: {final_ic_ir:.4f}")
        logger.info(f"  Positive Rate: {final_pos_rate:.1%}")
        logger.info("=" * 80)

        # === 保存 ===
        output_path = f'storage/models/output/daily/alpha/continuous_rank_ic_{"_".join(map(str, years))}.parquet'

        final_df = df.select(['date', 'symbol_index', 'alpha_final', 'label']).drop_nulls()
        final_df.write_parquet(output_path)
        logger.info(f"\nResults saved to {output_path}")

        # 清理
        del df, ic_df
        gc.collect()

        dbg.summary()

        return {
            'final_ic_mean': final_ic_mean,
            'final_ic_std': final_ic_std,
            'final_ic_ir': final_ic_ir,
            'final_pos_rate': final_pos_rate,
            'selected_alphas': selected_alpha_cols,
            'weights': weight_dict,
            'output_path': output_path,
            'years': years
        }

    def run_adaptive(self, periods: List[str] = None, years: List[int] = None) -> Dict[str, Any]:
        """
        自适应训练模式 - 多年分批训练（工业级方案）
        
        核心特性：
        1. 分批加载多年数据，控制内存使用
        2. 累积学习Regime权重
        3. 全Polars向量化计算
        4. 符号自动修正
        5. 权重归一化
        
        调用方式：
            th.run(mode='adaptive')
            th.run_incremental(mode='adaptive')  # 增量训练
        
        Returns:
            Dict: 包含训练结果和信号数据
        """
        if years is None:
            years = [2020, 2021, 2022, 2023, 2024, 2025]

        trainer = AdaptiveTrainer(self)
        return trainer.train_multi_year(years=years, batch_size=2)

    def run_event_analysis(self, periods: List[str] = None, years: List[int] = None) -> Dict[str, Any]:
        """
        事件因子分析模式 - 仅生成和分析事件因子

        使用方式：
            th.run(mode='event_only')
            th.run_event_analysis(years=[2025])

        Returns:
            Dict: 事件统计和IC分析结果
        """
        import gc
        logger.info("=" * 80)
        logger.info("Event Analysis Mode")
        logger.info("=" * 80)

        if years is None:
            years = [2025]

        df = self.loader._load_single_period('daily', years=years)
        if df is None:
            logger.error("Failed to load data")
            return None

        logger.info(f"Loaded {len(df):,} records")

        from trainer.event_engine import EventEngine
        event_engine = EventEngine()

        df = event_engine.generate(df)
        logger.info("Generated event factors")

        event_summary = event_engine.get_event_summary(df)
        logger.info(f"\n事件统计：\n{event_summary}")

        if 'label' not in df.columns:
            if 'future_return' in df.columns:
                df = df.with_columns([pl.col('future_return').alias('label')])
            elif 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
                df = df.with_columns([pl.col('future_return').alias('label')])

        event_cols = [c for c in df.columns if c.startswith('event_')]
        logger.info(f"\n共 {len(event_cols)} 个事件因子")

        if event_cols:
            logger.info("\n" + "=" * 80)
            logger.info("事件因子 IC 透明分析")
            logger.info("=" * 80)

            ic_df = self.ic_engine.compute_transparent(df, event_cols)
            if not ic_df.is_empty():
                logger.info(f"\n{ic_df}")

                explanation = self.ic_engine.get_ic_explanation(ic_df)
                logger.info(f"\n{explanation}")

        return {
            'event_summary': event_summary,
            'n_events': len(event_cols),
            'years': years
        }

    def _run_adaptive_incremental(self, periods: List[str] = None) -> Dict[str, Any]:
        """
        自适应增量训练 - 仅训练新日期数据

        流程：
        1. 加载增量数据
        2. 更新Regime权重（使用新数据微调）
        3. 生成新信号
        4. 输出

        Args:
            periods: 数据周期

        Returns:
            Dict: 训练结果
        """
        import gc
        logger.info("=" * 80)
        logger.info("Adaptive Incremental Training Mode")
        logger.info("=" * 80)

        if periods is None:
            periods = self.periods

        self.state_manager.update_task('incremental_training', 'incremental_adaptive')

        checkpoint = self.state_manager.get_checkpoint()
        incremental_date = self.state_manager.state.get('incremental_date')

        # Step 1: 加载增量数据
        self.state_manager.update_progress(10, "Loading incremental data...")
        logger.info(f"Step 1: Loading data since {incremental_date}")

        daily_pl = self.loader._load_single_period('daily', years=None)
        if daily_pl is None:
            logger.error("Failed to load daily data")
            return None

        if incremental_date:
            daily_pl = daily_pl.filter(pl.col('date') > incremental_date)

        if len(daily_pl) < 50:
            logger.info("No new data since last training")
            return None

        logger.info(f"New data: {len(daily_pl):,} records")

        # Step 2: 加载历史数据进行Regime学习
        self.state_manager.update_progress(30, "Loading historical data for Regime learning...")
        hist_years = [2023, 2024, 2025]
        hist_pl = self.loader._load_single_period('daily', years=hist_years)

        min60_years = [y for y in hist_years if y >= 2022]
        min60_pl = self.loader._load_single_period('min60', years=min60_years)

        if hist_pl is not None and min60_pl is not None:
            df = self.multi_freq_builder.transform(hist_pl, min60_pl)
            del hist_pl, min60_pl
        else:
            df = daily_pl

        gc.collect()

        # Step 3: 确保有label
        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([
                pl.col('future_return').alias('label')
            ])

        # Step 4: 获取因子列表
        factor_cols = [col for col in df.columns
                      if col not in ['date', 'symbol_index', 'symbol', 'stock_code',
                                    'close', 'open', 'high', 'low', 'volume', 'amount',
                                    'future_return', 'label']]

        logger.info(f"Using {len(factor_cols)} factors")

        # Step 5: Regime Engine
        self.state_manager.update_progress(50, "Regime detection...")
        logger.info("Step 5: RegimeEngine.compute_regime()")

        regime_engine = RegimeEngine()
        regime_df = regime_engine.compute_regime(df)
        df = df.join(regime_df, on='date', how='left')

        # Step 6: Regime Learner
        self.state_manager.update_progress(65, "RegimeLearner: Learning weights...")
        logger.info("Step 6: RegimeLearner.fit()")

        learner = RegimeLearner()
        regime_weights = learner.fit(df, factor_cols, label_col='label')

        if not regime_weights:
            logger.error("RegimeLearner failed")
            return None

        # Step 7: Dynamic Alpha + Signal
        self.state_manager.update_progress(80, "DynamicAlpha + SignalEnhancer...")

        dyn_alpha = DynamicAlpha()
        df = dyn_alpha.apply(df, regime_weights)

        enhancer = SignalEnhancer()
        df = enhancer.enhance(df)

        signal_counts = df.group_by('signal').count()
        logger.info(f"Signal distribution:\n{signal_counts}")

        # Step 8: 保存结果
        self.state_manager.update_progress(95, "Saving results...")
        logger.info("Step 8: OutputEngine.save()")

        test_year = 2025
        output_path = self.output_engine.save(
            df.select(['date', 'symbol_index', 'alpha_dyn', 'rank', 'zscore', 'signal', 'regime']),
            filename=f'adaptive_signals_incremental_{test_year}.parquet'
        )

        self.state_manager.complete_training()

        logger.info("=" * 80)
        logger.info("Adaptive Incremental Training completed!")
        logger.info("=" * 80)

        return {
            'regime_weights': regime_weights,
            'signal_counts': signal_counts.to_dict(as_series=False),
            'output_path': output_path,
            'mode': 'adaptive_incremental'
        }

    def _run_signal_only(self, periods: List[str] = None) -> Dict[str, Any]:
        """
        Signal Only模式 - 仅生成信号，不训练

        使用已保存的Regime权重生成信号

        Args:
            periods: 数据周期

        Returns:
            Dict: 信号数据
        """
        import gc
        logger.info("=" * 80)
        logger.info("Signal Only Mode")
        logger.info("=" * 80)

        if periods is None:
            periods = self.periods

        # Step 1: 加载最新权重
        self.state_manager.update_progress(10, "Loading saved weights...")
        logger.info("Step 1: Loading saved regime weights")

        learner = RegimeLearner()
        weights_path = self.config['storage'].get('model_path', 'storage/models')
        import os
        regime_weights_file = os.path.join(weights_path, 'regime_weights.json')

        if os.path.exists(regime_weights_file):
            regime_weights = learner.load_weights(regime_weights_file)
            logger.info(f"Loaded weights from {regime_weights_file}")
        else:
            logger.warning("No saved weights found, running adaptive training first")
            return self.run_adaptive(periods=periods)

        # Step 2: 加载最新数据
        self.state_manager.update_progress(30, "Loading latest data...")
        logger.info("Step 2: Loading latest data")

        daily_pl = self.loader._load_single_period('daily', years=[2025])
        if daily_pl is None:
            logger.error("Failed to load data")
            return None

        logger.info(f"Loaded {len(daily_pl):,} records")

        # Step 3: Regime Engine
        self.state_manager.update_progress(50, "Regime detection...")
        logger.info("Step 3: RegimeEngine.compute_regime()")

        regime_engine = RegimeEngine()
        regime_df = regime_engine.compute_regime(daily_pl)
        daily_pl = daily_pl.join(regime_df, on='date', how='left')

        # Step 4: Dynamic Alpha + Signal
        self.state_manager.update_progress(70, "DynamicAlpha + SignalEnhancer...")

        dyn_alpha = DynamicAlpha()
        daily_pl = dyn_alpha.apply(daily_pl, regime_weights)

        enhancer = SignalEnhancer()
        daily_pl = enhancer.enhance(daily_pl)

        signal_counts = daily_pl.group_by('signal').count()
        logger.info(f"Signal distribution:\n{signal_counts}")

        # Step 5: 保存结果
        self.state_manager.update_progress(90, "Saving signals...")
        logger.info("Step 5: OutputEngine.save()")

        output_path = self.output_engine.save(
            daily_pl.select(['date', 'symbol_index', 'alpha_dyn', 'rank', 'zscore', 'signal', 'regime']),
            filename='adaptive_signals_latest.parquet'
        )

        logger.info("=" * 80)
        logger.info("Signal Only completed!")
        logger.info("=" * 80)

        return {
            'signal_counts': signal_counts.to_dict(as_series=False),
            'output_path': output_path,
            'mode': 'signal_only'
        }

    def _get_factor_list(self, df):
        """获取可用的因子列表"""
        all_columns = df.columns
        exclude = ['date', 'symbol_index', 'future_return', 'close']
        return [col for col in all_columns if col not in exclude]

    def run_wf_ic_analysis(self):
        """
        执行Walk-Forward IC分析：
        - 训练3年 → 测试1年（滚动）
        - 2019–2021 → 测试 2022
        - 2020–2022 → 测试 2023
        - 2021–2023 → 测试 2024
        - 2022–2024 → 测试 2025
        - 2023–2025 → 测试 2026
        
        输出核心指标：
        - WF_IC_mean: 所有测试年份IC均值的均值
        - WF_IC_std: 所有测试年份IC均值的标准差
        - WF_positive_rate: IC为正的测试年份比例
        
        同时输出每一年份内部的IC时间序列
        """
        logger.info("=" * 80)
        logger.info("Walk-Forward IC分析启动")
        logger.info("方案：训练3年 → 测试1年（滚动窗口）")
        logger.info("=" * 80)

        # 定义滚动窗口配置
        wf_configs = [
            {'train_years': [2019, 2020, 2021], 'test_year': 2022},
            {'train_years': [2020, 2021, 2022], 'test_year': 2023},
            {'train_years': [2021, 2022, 2023], 'test_year': 2024},
            {'train_years': [2022, 2023, 2024], 'test_year': 2025},
            {'train_years': [2023, 2024, 2025], 'test_year': 2026},
        ]

        # 获取因子列表（只加载一小部分数据来获取列名）
        sample_df = self.loader._load_single_period('daily', years=[2025])
        if sample_df is None:
            logger.error("无法获取因子列表")
            return None

        factor_list = self.ic_engine._get_factor_columns(sample_df)
        logger.info(f"使用 {len(factor_list)} 个因子进行分析")

        # 限制因子数量以减少内存使用
        if len(factor_list) > 30:
            logger.info(f"因子数量较多，取前30个进行分析")
            factor_list = factor_list[:30]

        all_wf_results = []
        yearly_ic_series = {}

        for idx, config in enumerate(wf_configs):
            train_years = config['train_years']
            test_year = config['test_year']

            logger.info(f"\n--- 滚动窗口 {idx+1}/{len(wf_configs)}: 训练 {train_years} → 测试 {test_year} ---")

            # 加载训练数据
            logger.info(f"加载训练数据: {train_years}")
            train_df = self.loader._load_single_period('daily', years=train_years)
            if train_df is None or len(train_df) == 0:
                logger.warning(f"无法加载训练数据，跳过")
                continue

            # 加载测试数据
            logger.info(f"加载测试数据: {test_year}")
            test_df = self.loader._load_single_period('daily', years=[test_year])
            if test_df is None or len(test_df) == 0:
                logger.warning(f"无法加载测试数据，跳过")
                continue

            # 添加未来收益
            if 'future_return' not in train_df.columns and 'close' in train_df.columns:
                train_df = train_df.with_columns([
                    (pl.col('close').shift(-self.config['trainer'].get('holding_period', 20)) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            if 'future_return' not in test_df.columns and 'close' in test_df.columns:
                test_df = test_df.with_columns([
                    (pl.col('close').shift(-self.config['trainer'].get('holding_period', 20)) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])

            train_size = len(train_df)
            test_size = len(test_df)
            logger.info(f"训练样本数: {train_size:,}")
            logger.info(f"测试样本数: {test_size:,}")

            # 计算训练集IC
            logger.info("计算训练集IC...")
            train_ic_results = self.ic_engine.calculate_ic(train_df, factor_list=factor_list, parallel=False)
            train_ic_df = self.ic_engine.get_ic_summary(train_ic_results)
            train_ic_mean = train_ic_df['spearman_ic'].mean() if not train_ic_df.empty else 0.0
            logger.info(f"训练集IC均值: {train_ic_mean:.4f}")

            # 释放训练数据内存
            del train_df

            # 计算测试集IC
            logger.info("计算测试集IC...")
            test_ic_results = self.ic_engine.calculate_ic(test_df, factor_list=factor_list, parallel=False)
            test_ic_df = self.ic_engine.get_ic_summary(test_ic_results)

            if test_ic_df.empty:
                logger.warning("测试集IC计算为空，跳过")
                del test_df
                continue

            test_ic_mean = test_ic_df['spearman_ic'].mean()
            test_ic_std = test_ic_df['spearman_ic'].std()
            test_ic_positive_rate = (test_ic_df['spearman_ic'] > 0).mean()

            logger.info(f"测试集IC均值: {test_ic_mean:.4f}")
            logger.info(f"测试集IC标准差: {test_ic_std:.4f}")
            logger.info(f"测试集IC正率: {test_ic_positive_rate:.1%}")

            # 计算测试集IC时间序列
            logger.info("计算测试集IC时间序列...")
            from trainer.ic_engine import ICEngine as ICEngineV1
            ic_engine_v1 = ICEngineV1(self.config)
            test_ic_by_date = ic_engine_v1.calculate_ic_by_date(test_df, factor_list=factor_list)
            
            # 转换为DataFrame格式
            ic_records = []
            dates = sorted(test_ic_by_date.keys())
            for date in dates:
                daily_ic = test_ic_by_date[date]
                for factor, ic_val in daily_ic.items():
                    ic_records.append({
                        'date': date,
                        'factor': factor,
                        'ic': ic_val
                    })
            test_ic_ts = pd.DataFrame(ic_records)
            yearly_ic_series[test_year] = test_ic_ts

            # 释放测试数据内存
            del test_df

            # 保存结果
            all_wf_results.append({
                'train_period': f"{train_years[0]}-{train_years[-1]}",
                'test_year': test_year,
                'train_ic_mean': train_ic_mean,
                'test_ic_mean': test_ic_mean,
                'test_ic_std': test_ic_std,
                'test_ic_positive_rate': test_ic_positive_rate,
                'train_samples': train_size,
                'test_samples': test_size
            })

        # 汇总结果
        wf_results_df = pd.DataFrame(all_wf_results)

        # 计算核心指标
        if len(wf_results_df) > 0:
            wf_ic_mean = wf_results_df['test_ic_mean'].mean()
            wf_ic_std = wf_results_df['test_ic_mean'].std()
            wf_positive_rate = (wf_results_df['test_ic_mean'] > 0).mean()
        else:
            wf_ic_mean = 0.0
            wf_ic_std = 0.0
            wf_positive_rate = 0.0

        # 打印报告
        self._print_wf_ic_report({
            'summary': {
                'WF_IC_mean': wf_ic_mean,
                'WF_IC_std': wf_ic_std,
                'WF_positive_rate': wf_positive_rate
            },
            'detailed_results': wf_results_df,
            'yearly_ic_series': yearly_ic_series,
            'factor_list': factor_list
        })

        logger.info("\n" + "=" * 80)
        logger.info("Walk-Forward IC分析完成")
        logger.info("=" * 80)

        return {
            'summary': {
                'WF_IC_mean': wf_ic_mean,
                'WF_IC_std': wf_ic_std,
                'WF_positive_rate': wf_positive_rate
            },
            'detailed_results': wf_results_df,
            'yearly_ic_series': yearly_ic_series,
            'factor_list': factor_list
        }

    def run_wf_ic_analysis_1y(self):
        """
        执行Walk-Forward IC分析（训练1年→测试1年）：
        - 2021 → 测试 2022
        - 2022 → 测试 2023
        - 2023 → 测试 2024
        - 2024 → 测试 2025
        - 2025 → 测试 2026

        输出核心指标：
        - WF_IC_mean: 所有测试年份IC均值的均值
        - WF_IC_std: 所有测试年份IC均值的标准差
        - WF_positive_rate: IC为正的测试年份比例

        同时输出每一年份内部的IC时间序列
        """
        import gc
        logger.info("=" * 80)
        logger.info("Walk-Forward IC分析启动")
        logger.info("方案：训练1年 → 测试1年（滚动窗口）")
        logger.info("=" * 80)

        wf_configs = [
            {'train_years': [2021], 'test_year': 2022},
            {'train_years': [2022], 'test_year': 2023},
            {'train_years': [2023], 'test_year': 2024},
            {'train_years': [2024], 'test_year': 2025},
            {'train_years': [2025], 'test_year': 2026},
        ]

        sample_df = self.loader._load_single_period('daily', years=[2025])
        if sample_df is None:
            logger.error("无法获取因子列表")
            return None

        factor_list = self.ic_engine._get_factor_columns(sample_df)
        logger.info(f"使用 {len(factor_list)} 个因子进行分析")

        del sample_df
        gc.collect()

        if len(factor_list) > 30:
            logger.info(f"因子数量较多，取前30个进行分析")
            factor_list = factor_list[:30]

        all_wf_results = []
        yearly_ic_series = {}

        for idx, config in enumerate(wf_configs):
            train_years = config['train_years']
            test_year = config['test_year']

            logger.info(f"\n--- 滚动窗口 {idx+1}/{len(wf_configs)}: 训练 {train_years} → 测试 {test_year} ---")

            logger.info(f"加载训练数据: {train_years}")
            train_df = self.loader._load_single_period('daily', years=train_years)
            if train_df is None or len(train_df) == 0:
                logger.warning(f"无法加载训练数据，跳过")
                continue

            logger.info(f"加载测试数据: {test_year}")
            test_df = self.loader._load_single_period('daily', years=[test_year])
            if test_df is None or len(test_df) == 0:
                logger.warning(f"无法加载测试数据，跳过")
                del train_df
                continue

            if 'future_return' not in train_df.columns and 'close' in train_df.columns:
                train_df = train_df.with_columns([
                    (pl.col('close').shift(-self.config['trainer'].get('holding_period', 20)) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            if 'future_return' not in test_df.columns and 'close' in test_df.columns:
                test_df = test_df.with_columns([
                    (pl.col('close').shift(-self.config['trainer'].get('holding_period', 20)) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])

            train_size = len(train_df)
            test_size = len(test_df)
            logger.info(f"训练样本数: {train_size:,}")
            logger.info(f"测试样本数: {test_size:,}")

            logger.info("计算训练集IC...")
            train_ic_results = self.ic_engine.calculate_ic(train_df, factor_list=factor_list, parallel=False)
            train_ic_df = self.ic_engine.get_ic_summary(train_ic_results)
            train_ic_mean = train_ic_df['spearman_ic'].mean() if not train_ic_df.empty else 0.0
            logger.info(f"训练集IC均值: {train_ic_mean:.4f}")

            del train_df
            gc.collect()

            logger.info("计算测试集IC...")
            test_ic_results = self.ic_engine.calculate_ic(test_df, factor_list=factor_list, parallel=False)
            test_ic_df = self.ic_engine.get_ic_summary(test_ic_results)

            if test_ic_df.empty:
                logger.warning("测试集IC计算为空，跳过")
                del test_df
                continue

            test_ic_mean = test_ic_df['spearman_ic'].mean()
            test_ic_std = test_ic_df['spearman_ic'].std()
            test_ic_positive_rate = (test_ic_df['spearman_ic'] > 0).mean()

            logger.info(f"测试集IC均值: {test_ic_mean:.4f}")
            logger.info(f"测试集IC标准差: {test_ic_std:.4f}")
            logger.info(f"测试集IC正率: {test_ic_positive_rate:.1%}")

            logger.info("计算测试集IC时间序列...")
            from trainer.ic_engine import ICEngine as ICEngineV1
            ic_engine_v1 = ICEngineV1(self.config)
            test_ic_by_date = ic_engine_v1.calculate_ic_by_date(test_df, factor_list=factor_list)

            ic_records = []
            dates = sorted(test_ic_by_date.keys())
            for date in dates:
                daily_ic = test_ic_by_date[date]
                for factor, ic_val in daily_ic.items():
                    ic_records.append({
                        'date': date,
                        'factor': factor,
                        'ic': ic_val
                    })
            test_ic_ts = pd.DataFrame(ic_records)
            yearly_ic_series[test_year] = test_ic_ts

            del test_df
            gc.collect()

            all_wf_results.append({
                'train_period': f"{train_years[0]}",
                'test_year': test_year,
                'train_ic_mean': train_ic_mean,
                'test_ic_mean': test_ic_mean,
                'test_ic_std': test_ic_std,
                'test_ic_positive_rate': test_ic_positive_rate,
                'train_samples': train_size,
                'test_samples': test_size
            })

        wf_results_df = pd.DataFrame(all_wf_results)

        if len(wf_results_df) > 0:
            wf_ic_mean = wf_results_df['test_ic_mean'].mean()
            wf_ic_std = wf_results_df['test_ic_mean'].std()
            wf_positive_rate = (wf_results_df['test_ic_mean'] > 0).mean()
        else:
            wf_ic_mean = 0.0
            wf_ic_std = 0.0
            wf_positive_rate = 0.0

        self._print_wf_ic_report({
            'summary': {
                'WF_IC_mean': wf_ic_mean,
                'WF_IC_std': wf_ic_std,
                'WF_positive_rate': wf_positive_rate
            },
            'detailed_results': wf_results_df,
            'yearly_ic_series': yearly_ic_series,
            'factor_list': factor_list
        })

        logger.info("\n" + "=" * 80)
        logger.info("Walk-Forward IC分析完成 (1年训练窗口)")
        logger.info("=" * 80)

        return {
            'summary': {
                'WF_IC_mean': wf_ic_mean,
                'WF_IC_std': wf_ic_std,
                'WF_positive_rate': wf_positive_rate
            },
            'detailed_results': wf_results_df,
            'yearly_ic_series': yearly_ic_series,
            'factor_list': factor_list
        }

    def _print_wf_ic_report(self, results):
        """打印Walk-Forward IC分析报告"""
        print("\n" + "=" * 80)
        print("Walk-Forward IC分析报告")
        print("=" * 80)

        # 核心指标
        print("\n【核心指标汇总】")
        print(f"WF_IC_mean:      {results['summary']['WF_IC_mean']:.4f}")
        print(f"WF_IC_std:       {results['summary']['WF_IC_std']:.4f}")
        print(f"WF_positive_rate: {results['summary']['WF_positive_rate']:.1%}")

        # 详细结果
        print("\n" + "=" * 80)
        print("【各滚动窗口详细结果】")
        print("=" * 80)
        detailed_df = results['detailed_results']
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_rows', None)
        print(detailed_df.to_string(index=False))
        print()

        # 各年份IC时间序列
        print("\n" + "=" * 80)
        print("【各测试年份IC时间序列 - 按日期统计】")
        print("=" * 80)
        
        for year, ic_ts in results['yearly_ic_series'].items():
            if not ic_ts.empty:
                print(f"\n{'='*40}")
                print(f"=== {year}年 IC时间序列 ===")
                print(f"{'='*40}")
                
                # 按日期汇总每天的IC均值
                daily_ic = ic_ts.groupby('date')['ic'].agg(['mean', 'std', 'count']).reset_index()
                daily_ic.columns = ['date', 'ic_mean', 'ic_std', 'n_factors']
                daily_ic = daily_ic.sort_values('date')
                
                print(f"\n--- {year}年每日IC汇总 (共{len(daily_ic)}个交易日) ---")
                print(f"{'日期':<12} {'IC均值':>10} {'IC标准差':>10} {'因子数':>8}")
                print("-" * 45)
                
                for _, row in daily_ic.iterrows():
                    print(f"{str(row['date']):<12} {row['ic_mean']:>+10.4f} {row['ic_std']:>10.4f} {int(row['n_factors']):>8}")
                
                # 按因子汇总
                print(f"\n--- {year}年各因子IC汇总 ---")
                factor_ic = ic_ts.groupby('factor')['ic'].agg(['mean', 'std']).reset_index()
                factor_ic.columns = ['factor', 'ic_mean', 'ic_std']
                factor_ic = factor_ic.sort_values('ic_mean', ascending=False)
                
                print(f"\n{'因子':<15} {'IC均值':>10} {'IC标准差':>10}")
                print("-" * 40)
                for _, row in factor_ic.iterrows():
                    print(f"{row['factor']:<15} {row['ic_mean']:>+10.4f} {row['ic_std']:>10.4f}")
                
                # 年份统计
                mean_ic = ic_ts['ic'].mean()
                std_ic = ic_ts['ic'].std()
                pos_rate = (ic_ts['ic'] > 0).mean()
                n_dates = ic_ts['date'].nunique()
                
                print(f"\n--- {year}年统计汇总 ---")
                print(f"  交易日数: {n_dates}")
                print(f"  IC均值:   {mean_ic:+.4f}")
                print(f"  IC标准差: {std_ic:.4f}")
                print(f"  IC正率:   {pos_rate:.1%}")
                print()

    def run_wf_alpha_factory(self):
        """
        执行Walk-Forward Alpha工厂：
        - 训练3年 → 测试1年（滚动）
        - 2019–2021 → 测试 2022
        - 2020–2022 → 测试 2023
        - 2021–2023 → 测试 2024
        - 2022–2024 → 测试 2025
        - 2023–2025 → 测试 2026
        
        每个窗口：
        - 在训练窗口上生成和选择Alpha
        - 组合Alpha
        - 在测试窗口上评估
        """
        logger.info("=" * 80)
        logger.info("Walk-Forward Alpha工厂启动")
        logger.info("方案：训练3年 → 测试1年（滚动窗口）")
        logger.info("=" * 80)

        # 定义滚动窗口配置
        wf_configs = [
            {'train_years': [2019, 2020, 2021], 'test_year': 2022},
            {'train_years': [2020, 2021, 2022], 'test_year': 2023},
            {'train_years': [2021, 2022, 2023], 'test_year': 2024},
            {'train_years': [2022, 2023, 2024], 'test_year': 2025},
            {'train_years': [2023, 2024, 2025], 'test_year': 2026},
        ]

        all_wf_results = []
        yearly_results = {}

        for idx, config in enumerate(wf_configs):
            train_years = config['train_years']
            test_year = config['test_year']

            logger.info(f"\n{'='*80}")
            logger.info(f"--- 滚动窗口 {idx+1}/{len(wf_configs)}: 训练 {train_years} → 测试 {test_year} ---")
            logger.info(f"{'='*80}")

            # 加载训练数据
            logger.info(f"加载训练数据: {train_years}")
            train_df = self.loader._load_single_period('daily', years=train_years)
            if train_df is None or len(train_df) == 0:
                logger.warning(f"无法加载训练数据，跳过")
                continue

            # 添加future_return
            if 'future_return' not in train_df.columns and 'close' in train_df.columns:
                train_df = train_df.with_columns([
                    (pl.col('close').shift(-self.config['trainer'].get('holding_period', 20)) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])

            logger.info(f"训练样本数: {len(train_df):,}")

            # Step 1: 获取因子并生成候选
            raw_factors = self._get_factor_list(train_df)
            logger.info(f"基础因子数: {len(raw_factors)}")

            # 生成候选Alpha (Polars)
            logger.info(f"生成候选Alpha...")
            alpha_gen = AlphaGenerator()
            candidates = alpha_gen.generate_multi(
                train_df,
                None,
                n_candidates=40,
                cross_ratio=0.2
            )
            logger.info(f"生成候选数: {len(candidates)}")

            if not candidates:
                logger.warning(f"没有生成候选，跳过")
                continue

            # Step 2: 预审计
            logger.info(f"预审计候选...")
            pre_audited = []
            for alpha in candidates:
                if alpha_pre_audit(alpha, train_df):
                    pre_audited.append(alpha)

            logger.info(f"预审计通过: {len(pre_audited)}")

            if not pre_audited:
                logger.warning(f"预审计后为空，跳过")
                continue

            # Step 3: WalkForward选择
            logger.info(f"WalkForward选择...")
            wf_selected = self.walkforward.run_alpha_selection(
                pre_audited,
                train_df,
                max_selected=10,
                min_ic=0.003,
                min_ir=0.05
            )
            logger.info(f"WalkForward选择: {len(wf_selected)}")

            if not wf_selected:
                logger.warning(f"WalkForward未选择任何，跳过")
                continue

            # Step 4: 组合
            logger.info(f"组合Alpha...")
            final_alpha = combine_multi(wf_selected, train_df, method='ic')

            if final_alpha is None:
                logger.warning(f"组合失败，跳过")
                continue

            # Step 5: 加载测试数据
            logger.info(f"加载测试数据: {test_year}")
            test_df = self.loader._load_single_period('daily', years=[test_year])
            if test_df is None or len(test_df) == 0:
                logger.warning(f"无法加载测试数据，跳过")
                continue

            if 'future_return' not in test_df.columns and 'close' in test_df.columns:
                test_df = test_df.with_columns([
                    (pl.col('close').shift(-self.config['trainer'].get('holding_period', 20)) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            logger.info(f"测试样本数: {len(test_df):,}")

            # Step 6: 在测试数据上评估
            logger.info(f"在测试数据上评估...")

            # 先在测试数据上重新生成和组合 (只针对有date/symbol匹配的)
            try:
                # 我们可以通过在测试数据上再次组合吗？或者需要保存alpha表达式
                # 或者，我们可以在训练窗口和测试窗口有重叠的日期上计算
                # 这里，我们直接在完整测试数据上应用组合
                # 为了这个目的，我们简单地将测试数据与训练数据的alpha连接

                # 重新在完整数据上运行一遍
                test_df = test_df.with_columns([
                    final_alpha.alias('alpha')
                ])
            except:
                logger.warning(f"无法在测试数据上应用alpha，跳过")
                continue

            # 过滤null
            test_df_valid = test_df.select(['date', 'symbol_index', 'alpha', 'future_return']).drop_nulls()

            if len(test_df_valid) < 1000:
                logger.warning(f"有效数据太少，跳过")
                continue

            # 计算每日IC
            daily_ic = test_df_valid.group_by('date').agg(
                pl.corr('alpha', 'future_return').alias('ic')
            ).sort('date')

            # 过滤无效值
            daily_ic = daily_ic.filter(pl.col('ic').is_not_nan())

            if len(daily_ic) < 20:
                logger.warning(f"有效日期太少，跳过")
                continue

            # 计算统计
            mean_ic = daily_ic['ic'].mean()
            std_ic = daily_ic['ic'].std()
            ir = mean_ic / std_ic if std_ic > 0 else 0
            pos_rate = (daily_ic['ic'] > 0).mean()

            logger.info(f"=== {test_year}年测试结果 ===")
            logger.info(f"  IC均值:  {mean_ic:+.4f}")
            logger.info(f"  IC标准差: {std_ic:.4f}")
            logger.info(f"  IR:  {ir:+.4f}")
            logger.info(f"  正率: {pos_rate:.1%}")

            # 转换为pandas便于处理
            ic_ts = daily_ic.to_pandas()
            ic_ts['date'] = pd.to_datetime(ic_ts['date'])

            yearly_results[test_year] = {
                'ic_ts': ic_ts,
                'mean_ic': mean_ic,
                'std_ic': std_ic,
                'ir': ir,
                'pos_rate': pos_rate
            }

            all_wf_results.append({
                'train_period': f"{train_years[0]}-{train_years[-1]}",
                'test_year': test_year,
                'test_ic_mean': mean_ic,
                'test_ic_std': std_ic,
                'test_ir': ir,
                'test_positive_rate': pos_rate
            })

            logger.info(f"释放内存...")
            del train_df, test_df, test_df_valid, daily_ic

        # 汇总结果
        wf_results_df = pd.DataFrame(all_wf_results)

        if len(wf_results_df) > 0:
            wf_ic_mean = wf_results_df['test_ic_mean'].mean()
            wf_ic_std = wf_results_df['test_ic_mean'].std()
            wf_positive_rate = (wf_results_df['test_ic_mean'] > 0).mean()
        else:
            wf_ic_mean = 0.0
            wf_ic_std = 0.0
            wf_positive_rate = 0.0

        # 打印详细报告
        print("\n" + "=" * 80)
        print("【Walk-Forward 汇总报告】")
        print("=" * 80)

        print(f"\n【核心指标】")
        print(f"WF_IC_mean:       {wf_ic_mean:+.4f}")
        print(f"WF_IC_std:        {wf_ic_std:.4f}")
        print(f"WF_positive_rate: {wf_positive_rate:.1%}")

        print(f"\n【各窗口详细结果】")
        print(f"{'测试年份':<12} {'训练期':<15} {'IC均值':>12} {'IC标准差':>12} {'IR':>12} {'正率':>12}")
        print("-" * 75)
        for _, row in wf_results_df.iterrows():
            print(f"{int(row['test_year']):<12} {row['train_period']:<15} {row['test_ic_mean']:>+12.4f} {row['test_ic_std']:>12.4f} {row['test_ir']:>12.4f} {row['test_positive_rate']:>12.1%}")

        # 详细年份报告
        for test_year, year_res in yearly_results.items():
            ic_ts = year_res['ic_ts']

            print(f"\n{'='*80}")
            print(f"【{test_year}年 IC时间序列分析】")
            print(f"{'='*80}")

            print(f"\n1️⃣ IC时间序列分析")
            print(f"   {'指标':<15} {'值':>10} {'评估':<20}")
            print(f"   {'-'*45}")

            mean_ic_val = year_res['mean_ic']
            std_ic_val = year_res['std_ic']
            ir_val = year_res['ir']
            pos_rate_val = year_res['pos_rate']

            print(f"   {'平均IC':<15} {mean_ic_val:>+10.4f} ", end="")
            if abs(mean_ic_val) > 0.05:
                print("✅ 很高（接近顶级）")
            elif abs(mean_ic_val) > 0.02:
                print("✅ 正常")
            else:
                print("⚠️ 偏低")

            print(f"   {'IC标准差':<15} {std_ic_val:>10.4f} ", end="")
            if std_ic_val < 0.03:
                print("✅ 合理")
            elif std_ic_val < 0.05:
                print("⚠️ 偏高")
            else:
                print("❌ 过高")

            print(f"   {'IR':<15} {ir_val:>10.4f} ", end="")
            if ir_val > 0.8:
                print("✅ 优秀")
            elif ir_val > 0.5:
                print("✅ 正常")
            else:
                print("⚠️ 偏低")

            print(f"   {'正IC率':<15} {pos_rate_val:>9.1%} ", end="")
            if pos_rate_val > 0.8:
                print("⚠️ 偏高（需要警惕）")
            elif pos_rate_val > 0.5:
                print("✅ 正常")
            else:
                print("❌ 偏低")

            # 月度IC
            ic_ts['year_month'] = ic_ts['date'].dt.strftime('%Y-%m')
            monthly_ic = ic_ts.groupby('year_month').agg({
                'ic': ['mean', 'std', 'count']
            }).reset_index()
            monthly_ic.columns = ['year_month', 'ic_mean', 'ic_std', 'n_days']
            monthly_ic['ic_positive_rate'] = ic_ts.groupby('year_month').apply(
                lambda x: (x['ic'] > 0).mean()
            ).values
            monthly_ic = monthly_ic.sort_values('year_month')

            print(f"\n2️⃣ 月度IC详情（关键发现！）")
            print(f"   {'月份':<10} {'IC值':>10} {'正率':>10} {'评估':<15}")
            print(f"   {'-'*50}")
            for _, row in monthly_ic.iterrows():
                ic_v = row['ic_mean']
                pos_v = row['ic_positive_rate']
                if ic_v > 0.08:
                    eval_str = "✅ 很好"
                elif ic_v > 0.03:
                    eval_str = "✅ 正常"
                elif ic_v > 0:
                    eval_str = "⚠️ 偏低"
                else:
                    eval_str = "❌ 负IC！"
                print(f"   {row['year_month']:<10} {ic_v:>+10.4f} {pos_v:>9.1%} {eval_str:<15}")

            # IC衰减
            daily_ic_series = ic_ts.sort_values('date')['ic']
            decay_lags = [1, 3, 5, 10, 20]
            ic_decay = {}
            for lag in decay_lags:
                if len(daily_ic_series) > lag:
                    ic_current = np.array(daily_ic_series[lag:])
                    ic_lagged = np.array(daily_ic_series[:-lag])
                    if len(ic_current) > 10 and len(ic_lagged) > 10:
                        corr = np.corrcoef(ic_lagged, ic_current)[0,1]
                        if not np.isnan(corr):
                            ic_decay[f"IC(t+{lag})"] = corr

            if ic_decay:
                print(f"\n3️⃣ IC衰减分析")
                print(f"   {'滞后':<10} {'IC值':>10}")
                print(f"   {'-'*25}")
                for lag_name, lag_val in ic_decay.items():
                    print(f"   {lag_name:<10} {lag_val:>+10.4f}")

        logger.info(f"\n{'='*80}")
        logger.info(f"Walk-Forward Alpha工厂完成")
        logger.info(f"{'='*80}")

        return {
            'summary': {
                'WF_IC_mean': wf_ic_mean,
                'WF_IC_std': wf_ic_std,
                'WF_positive_rate': wf_positive_rate
            },
            'detailed_results': wf_results_df,
            'yearly_results': yearly_results
        }

    def reset(self):
        """重置所有状态"""
        self.state_manager.reset()
        self.loader.clear_cache()
        self.data_cache = {}
        self.current_results = {}
        logger.info("TrainHub reset complete")


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description='TrainHub - 统一训练入口')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--periods', type=str, default='daily,min60', help='数据周期，逗号分隔')
    parser.add_argument('--method', type=str, default='linear', help='训练方法')
    parser.add_argument('--incremental', action='store_true', help='增量训练')
    parser.add_argument('--compute-ic-only', action='store_true', help='仅计算IC')
    parser.add_argument('--walkforward-only', action='store_true', help='仅运行WalkForward')
    parser.add_argument('--output-alpha', action='store_true', help='输出Alpha')
    parser.add_argument('--show-state', action='store_true', help='显示状态')
    parser.add_argument('--reset', action='store_true', help='重置状态')
    parser.add_argument('--mode', type=str, default='default', 
                        choices=['default', 'alpha_factory', 'alpha_factory_multi', 'alpha_factory_rolling'],
                        help='运行模式：default默认，alpha_factoryAlpha工厂模式，alpha_factory_multi多周期Alpha工厂模式，alpha_factory_rolling滚动窗口Alpha工厂模式')
    parser.add_argument('--wf-ic', action='store_true', help='执行Walk-Forward IC分析（3年训练窗口）')
    parser.add_argument('--wf-ic-1y', action='store_true', help='执行Walk-Forward IC分析（1年训练窗口）')
    parser.add_argument('--wf-alpha', action='store_true', help='执行Walk-Forward Alpha工厂')

    args = parser.parse_args()

    periods = args.periods.split(',') if args.periods else ['daily', 'min60']

    # Walk-Forward IC分析使用IC引擎V1，因为V2没有calculate_ic_by_date方法
    if args.wf_ic:
        th = TrainHub(periods=periods, ic_version='v1')
    else:
        th = TrainHub(periods=periods)

    if args.reset:
        th.reset()
        return

    if args.show_state:
        th.show_state()
        return

    if args.wf_alpha:
        th.run_wf_alpha_factory()
    elif args.wf_ic:
        th.run_wf_ic_analysis()
    elif args.wf_ic_1y:
        th.run_wf_ic_analysis_1y()
    elif args.compute_ic_only:
        th.compute_ic()
    elif args.walkforward_only:
        th.walkforward_test()
    elif args.output_alpha:
        th.output_alpha(method=args.method)
    elif args.incremental:
        th.run(incremental=True, mode=args.mode)
    else:
        th.run(mode=args.mode)


if __name__ == '__main__':
    main()
