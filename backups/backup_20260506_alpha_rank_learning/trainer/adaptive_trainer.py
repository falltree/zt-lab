import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('adaptive_trainer')


class AdaptiveTrainer:
    """
    自适应训练器 - 支持多年分批训练
    
    核心特性：
    1. 分批加载多年数据，控制内存使用
    2. 累积学习Regime权重
    3. 全Polars向量化计算
    4. 符号自动修正
    5. 权重归一化
    """

    def __init__(self, trainhub):
        self.th = trainhub
        self.config = trainhub.config

    def train_multi_year(self, years: List[int] = None, batch_size: int = 2) -> Dict[str, Any]:
        """
        多年分批训练主入口
        
        Args:
            years: 训练年份列表
            batch_size: 每批处理的年份数
            
        Returns:
            Dict: 训练结果
        """
        import gc
        
        if years is None:
            years = [2020, 2021, 2022, 2023, 2024, 2025]

        logger.info("=" * 80)
        logger.info("Multi-Year Adaptive Training")
        logger.info(f"Years: {years}, Batch Size: {batch_size}")
        logger.info("=" * 80)

        # 累积权重存储
        cumulative_weights = {
            'trend': {},
            'range': {},
            'high_vol': {}
        }
        cumulative_samples = {
            'trend': 0,
            'range': 0,
            'high_vol': 0
        }

        # 分批处理
        for i in range(0, len(years), batch_size):
            batch_years = years[i:i+batch_size]
            logger.info(f"\n--- 批次 {i//batch_size + 1}: {batch_years} ---")

            # 加载批次数据
            daily_pl = self.th.loader._load_single_period('daily', years=batch_years)
            if daily_pl is None or len(daily_pl) == 0:
                logger.warning(f"批次 {batch_years} 数据为空，跳过")
                continue

            min60_years = [y for y in batch_years if y >= 2022]
            min60_pl = self.th.loader._load_single_period('min60', years=min60_years)

            logger.info(f"  Daily: {len(daily_pl):,} 条")
            if min60_pl is not None:
                logger.info(f"  Min60: {len(min60_pl):,} 条")

            # 特征融合
            if min60_pl is not None:
                df = self.th.multi_freq_builder.transform(daily_pl, min60_pl)
                del daily_pl, min60_pl
            else:
                df = daily_pl
                del daily_pl

            gc.collect()

            # 确保有label
            df = self._ensure_label(df)

            # 获取因子列（筛选有效因子）
            factor_cols = self._get_valid_factors(df)
            logger.info(f"  有效因子: {len(factor_cols)}")

            # Regime识别
            from trainer.regime_engine import RegimeEngine
            regime_engine = RegimeEngine()
            regime_df = regime_engine.compute_regime(df)
            df = df.join(regime_df, on='date', how='left')

            # 学习当前批次权重
            from trainer.regime_learner import RegimeLearner
            learner = RegimeLearner()
            batch_weights = learner.fit(df, factor_cols, label_col='label')

            # 累积权重（按样本数加权平均）
            self._accumulate_weights(cumulative_weights, cumulative_samples, batch_weights)

            del df
            gc.collect()

        # 整理最终权重（归一化 + 符号修正）
        final_weights = self._finalize_weights(cumulative_weights, cumulative_samples)

        # 使用最新一年数据生成信号
        latest_year = max(years)
        logger.info(f"\n--- 生成 {latest_year} 年信号 ---")
        
        signal_result = self._generate_signals(latest_year, final_weights)

        # 保存权重
        learner = RegimeLearner()
        import os
        weights_path = self.config['storage'].get('model_path', 'storage/models')
        learner.save_weights(final_weights, os.path.join(weights_path, 'regime_weights.json'))

        logger.info("\n" + "=" * 80)
        logger.info("Multi-Year Adaptive Training completed!")
        logger.info("=" * 80)

        return {
            'regime_weights': final_weights,
            'final_ic': signal_result.get('final_ic', 0),
            'final_ir': signal_result.get('final_ir', 0),
            'final_pos': signal_result.get('final_pos', 0),
            'signal_counts': signal_result.get('signal_counts', {}),
            'output_path': signal_result.get('output_path'),
            'trained_years': years,
            'mode': 'adaptive_multi_year'
        }

    def _ensure_label(self, df: pl.DataFrame) -> pl.DataFrame:
        """确保DataFrame有label列"""
        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])
        return df

    def _get_valid_factors(self, df: pl.DataFrame, include_events: bool = True) -> List[str]:
        """获取有效的因子列（筛选IC显著的前50个，支持事件因子）"""
        exclude_cols = {'date', 'symbol_index', 'symbol', 'stock_code',
                        'close', 'open', 'high', 'low', 'volume', 'amount',
                        'future_return', 'label', 'regime'}

        factor_cols = [col for col in df.columns if col not in exclude_cols]

        if include_events:
            from trainer.event_engine import EventEngine
            event_engine = EventEngine()
            df = event_engine.generate(df)
            event_cols = [c for c in df.columns if c.startswith('event_')]
            factor_cols.extend(event_cols)
            logger.info(f"  添加 {len(event_cols)} 个事件因子")

        if len(factor_cols) <= 50:
            return factor_cols

        logger.info("\n  使用透明IC筛选Top因子...")
        ic_df = self.th.ic_engine.compute_transparent(df, factor_cols)

        if ic_df.is_empty():
            return factor_cols[:50]

        top_factors = ic_df.head(50)['factor'].tolist()

        return top_factors

    def _accumulate_weights(self, cumulative: Dict, samples: Dict, batch: List[Dict]):
        """累积权重（按样本数加权）"""
        for rw in batch:
            regime = rw['regime']
            batch_samples = rw.get('n_samples', 0)

            if batch_samples > 0:
                for factor, weight in rw['weights'].items():
                    if factor not in cumulative[regime]:
                        cumulative[regime][factor] = 0

                    total = samples[regime] + batch_samples
                    if total > 0:
                        cumulative[regime][factor] = (
                            cumulative[regime][factor] * samples[regime] +
                            weight * batch_samples
                        ) / total

                samples[regime] = total

    def _finalize_weights(self, weights: Dict, samples: Dict) -> List[Dict]:
        """最终化权重（归一化 + 符号修正）"""
        final = []

        for regime in ['trend', 'range', 'high_vol']:
            w = weights[regime]
            if not w:
                final.append({
                    'regime': regime,
                    'weights': {},
                    'n_samples': samples[regime],
                    'ic_mean': 0
                })
                continue

            # 归一化
            total_weight = sum(abs(v) for v in w.values())
            if total_weight > 0:
                w = {k: v / total_weight for k, v in w.items()}

            # 符号修正
            ic_mean = sum(w.values()) / len(w) if w else 0
            if ic_mean < -0.01:
                w = {k: -v for k, v in w.items()}
                ic_mean = -ic_mean

            final.append({
                'regime': regime,
                'weights': w,
                'n_samples': samples[regime],
                'ic_mean': ic_mean
            })

            logger.info(f"  {regime}: {len(w)}因子, {samples[regime]:,}样本, ic_mean={ic_mean:.4f}")

        return final

    def _generate_signals(self, year: int, weights: List[Dict]) -> Dict[str, Any]:
        """生成指定年份的信号"""
        import gc

        daily_pl = self.th.loader._load_single_period('daily', years=[year])
        min60_pl = self.th.loader._load_single_period('min60', years=[year])

        if min60_pl is not None:
            df = self.th.multi_freq_builder.transform(daily_pl, min60_pl)
            del daily_pl, min60_pl
        else:
            df = daily_pl
            del daily_pl

        gc.collect()

        # 添加label列（RegimeEngine需要）
        if 'label' not in df.columns:
            if 'future_return' not in df.columns and 'close' in df.columns:
                df = df.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
                ])
            df = df.with_columns([pl.col('future_return').alias('label')])

        # 添加regime
        from trainer.regime_engine import RegimeEngine
        regime_engine = RegimeEngine()
        regime_df = regime_engine.compute_regime(df)
        df = df.join(regime_df, on='date', how='left')

        # 动态Alpha
        from trainer.dynamic_alpha import DynamicAlpha
        dyn_alpha = DynamicAlpha()
        df = dyn_alpha.apply(df, weights)

        # Signal增强
        from trainer.signal_enhancer import SignalEnhancer
        enhancer = SignalEnhancer()
        df = enhancer.enhance(df)

        signal_counts = df.group_by('signal').count()
        logger.info(f"  信号分布:\n{signal_counts}")

        # IC验证
        final_ic = 0.0
        final_ir = 0.0
        final_pos = 0.0

        test_ic = self.th.ic_engine.calculate_ic(df, factor_list=['alpha_dyn'], parallel=False)
        test_ic_df = self.th.ic_engine.get_ic_summary(test_ic)

        if not test_ic_df.empty:
            final_ic = test_ic_df['spearman_ic'].mean()
            ic_std = test_ic_df['spearman_ic'].std()
            final_ir = final_ic / (ic_std + 1e-6)
            final_pos = (test_ic_df['spearman_ic'] > 0).mean()

            logger.info(f"  IC: {final_ic:.4f}, IR: {final_ir:.4f}, Positive Rate: {final_pos:.1%}")

        # 保存
        output_path = self.th.output_engine.export_alpha_scores(
            df.select(['date', 'symbol_index', 'alpha_dyn', 'rank', 'zscore', 'signal', 'regime']),
            alpha_col='alpha_dyn',
            filename=f'adaptive_signals_{year}_multi_year.parquet'
        )

        return {
            'final_ic': final_ic,
            'final_ir': final_ir,
            'final_pos': final_pos,
            'signal_counts': signal_counts.to_dict(as_series=False),
            'output_path': output_path
        }