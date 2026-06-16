"""
结构化Alpha生成器 - 被 TrainHub 调用
支持单周期和多周期统一生成
"""

import pandas as pd
import numpy as np
import random
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha.alpha_generator')


class AlphaGenerator:
    """结构化Alpha生成器 - 支持多周期"""

    def __init__(self, config=None):
        self.config = config or {}
        self.max_factors_per_alpha = self.config.get('max_factors_per_alpha', 3)
        self.max_depth = self.config.get('max_depth', 2)
        
        # 操作模板库
        self.templates = {
            'single': [
                ('linear', lambda a: a),
                ('negate', lambda a: -a),
                ('abs', lambda a: a.abs()),
                ('square', lambda a: a ** 2),
                ('rank', lambda a: a.groupby(level=0).rank())
            ],
            'dual': [
                ('add', lambda a, b: a + b),
                ('sub', lambda a, b: a - b),
                ('mul', lambda a, b: a * b),
                ('div', lambda a, b: a / (b + 1e-8)),
                ('cond_sign', lambda a, b: a * np.sign(b)),
                ('cond_mul', lambda a, b: np.where(b > 0, a, -a))
            ],
            'cross_freq': [
                ('cross_mul', lambda d, i: d * i),
                ('cross_add', lambda d, i: d + i),
                ('cross_cond', lambda d, i: np.where(d > 0, i, -i)),
                ('cross_filter', lambda d, i: d * (i > 0)),
                ('cross_weighted', lambda d, i: (d + i) / 2)
            ]
        }

    def generate(self, factor_df, n_candidates=50):
        """
        生成候选Alpha（单周期模式）

        Args:
            factor_df: 包含CS因子的数据（date, symbol_index多索引）
            n_candidates: 候选Alpha数量

        Returns:
            List[pd.Series]: 候选Alpha列表
        """
        logger.info(f"Generating {n_candidates} candidate alphas (single freq)")

        if not isinstance(factor_df.index, pd.MultiIndex):
            if 'date' in factor_df.columns and 'symbol_index' in factor_df.columns:
                factor_df = factor_df.set_index(['date', 'symbol_index']).sort_index()
            else:
                raise ValueError("factor_df must have date and symbol_index columns")

        factor_names = factor_df.columns.tolist()

        candidates = []
        for i in range(n_candidates):
            alpha = self._generate_one_alpha(factor_df, factor_names)
            if alpha is not None and not alpha.isna().all():
                candidates.append(alpha)

        logger.info(f"Generated {len(candidates)} valid alpha candidates")
        return candidates

    def generate_multi(self, daily_df, intraday_df=None, n_candidates=50, cross_ratio=0.5):
        """
        生成多周期候选Alpha（支持Polars）

        Args:
            daily_df: 日线因子数据 (Polars DataFrame)
            intraday_df: 聚合后的日内因子数据 (可选)
            n_candidates: 候选Alpha数量
            cross_ratio: 跨周期Alpha的比例

        Returns:
            List[pl.Series]: 候选Alpha列表
        """
        logger.info("="*80)
        logger.info("Generating multi-frequency alphas (Polars)")
        logger.info("="*80)

        daily_factors = [col for col in daily_df.columns if col not in ['date', 'symbol_index']]

        candidates = []
        n_cross = int(n_candidates * cross_ratio) if intraday_df is not None else 0
        n_single = n_candidates - n_cross

        logger.info(f"Plan: {n_single} single-freq, {n_cross} cross-freq")

        # 生成单周期Alpha（基于日线）
        logger.info(f"Generating {n_single} single-frequency alphas")
        for i in range(n_single):
            alpha = self._generate_one_alpha_polars(daily_df, daily_factors)
            if alpha is not None:
                candidates.append(alpha)

        # 生成跨周期Alpha
        if intraday_df is not None:
            intraday_factors = [col for col in intraday_df.columns if col not in ['date', 'symbol_index']]
            logger.info(f"Generating {n_cross} cross-frequency alphas")
            for i in range(n_cross):
                alpha = self._generate_one_cross_freq_alpha_polars(daily_df, daily_factors, intraday_df, intraday_factors)
                if alpha is not None:
                    candidates.append(alpha)

        logger.info(f"Total: {len(candidates)} valid multi-frequency alphas")
        return candidates

    def _generate_one_alpha(self, factor_df, factor_names):
        """
        生成一个Alpha（简单版本，防止过拟合）
        """
        # 随机选择因子数量
        n_factors = random.randint(2, min(self.max_factors_per_alpha, len(factor_names)))
        selected_factors = random.sample(factor_names, n_factors)

        # 简单组合：线性加权（最稳健）
        weights = np.random.uniform(-1, 1, n_factors)
        weights = weights / (np.abs(weights).sum() + 1e-8)

        # 构建Alpha
        alpha = pd.Series(0, index=factor_df.index)
        for i, factor_name in enumerate(selected_factors):
            alpha += weights[i] * factor_df[factor_name]

        # 归一化（横截面）
        alpha = alpha.groupby(level=0).transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        return alpha

    def _generate_one_cross_freq_alpha(self, daily_df, daily_factors, intraday_df, intraday_factors):
        """
        生成一个跨周期Alpha
        """
        # 随机选择操作
        template_name, template_func = random.choice(self.templates['cross_freq'])
        
        # 随机选择日线和日内因子
        d_factor = random.choice(daily_factors)
        i_factor = random.choice(intraday_factors)
        
        # 获取因子数据
        d = daily_df[d_factor]
        i = intraday_df[i_factor]
        
        # 应用模板
        try:
            alpha = template_func(d, i)
            
            # 归一化（横截面）
            alpha = alpha.groupby(level=0).transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )
            
            logger.debug(f"Generated cross-alpha: {template_name}({d_factor}, {i_factor})")
            
            return alpha
        except Exception as e:
            logger.warning(f"Failed to generate cross-alpha: {e}")
            return None

    def _apply_operation(self, features, operation_name):
        """应用简单操作"""
        if len(features) == 1:
            x = features[0]
            if operation_name == 'negate':
                return -x
            elif operation_name == 'abs':
                return x.abs()
            return x
        elif len(features) >= 2:
            a, b = features[0], features[1]
            if operation_name == 'add':
                return a + b
            elif operation_name == 'sub':
                return a - b
            elif operation_name == 'mul':
                return a * b
            elif operation_name == 'and':
                # 条件与：同号相乘
                sign = np.sign(a) * np.sign(b)
                return sign * a.abs() * b.abs()
        return features[0] if len(features) > 0 else None

    def _generate_one_alpha_polars(self, factor_df, factor_names):
        """
        生成一个Alpha（Polars版本）
        """
        import polars as pl
        
        n_factors = random.randint(2, min(self.max_factors_per_alpha, len(factor_names)))
        selected_factors = random.sample(factor_names, n_factors)
        
        weights = np.random.uniform(-1, 1, n_factors)
        weights = weights / (np.abs(weights).sum() + 1e-8)
        
        expr = pl.lit(0.0)
        for i, factor_name in enumerate(selected_factors):
            expr = expr + weights[i] * pl.col(factor_name)
        
        alpha = factor_df.select(expr.alias('alpha'))['alpha']
        
        return alpha

    def _generate_one_cross_freq_alpha_polars(self, daily_df, daily_factors, intraday_df, intraday_factors):
        """
        生成一个跨周期Alpha（Polars版本）
        """
        import polars as pl
        
        template_name, template_func = random.choice(self.templates['cross_freq'])
        
        d_factor = random.choice(daily_factors)
        i_factor = random.choice(intraday_factors)
        
        d = daily_df[d_factor]
        i = intraday_df[i_factor]
        
        try:
            alpha = template_func(d.to_pandas(), i.to_pandas())
            
            return pl.Series(alpha)
        except Exception as e:
            logger.warning(f"Failed to generate cross-alpha: {e}")
            return None
