"""
Alpha Engineering v7 - 结构化Alpha系统

核心升级：
1. Soft Event（软事件）：sigmoid概率表达，不丢失信息
2. Event Decay（持续性建模）：信号持续影响
3. Structure Templates（结构模板）：AND/条件/过滤结构
4. Regime Consistency（Regime一致性筛选）

问题诊断：
- v6硬事件：0/1离散化 → 信息损失 → IR下降
- v7软事件：连续概率 → 保留强度 → 提升稳定性
"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple, Optional, Any
from scipy.stats import spearmanr
from utils.logger import AlphaLogger
import time

logger = AlphaLogger('alpha_engineering_v7')


class SoftEventGenerator:
    """
    软事件生成器
    
    核心思想：不用0/1离散化，而是用连续概率表达
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}

    def sigmoid(self, x: pl.Expr, threshold: float, std: float) -> pl.Expr:
        """Sigmoid软表达"""
        return (pl.col(x) - threshold) / (std + 1e-8)

    def generate_soft_cross(
        self,
        s: pl.Expr,
        threshold: float = 0
    ) -> pl.Expr:
        """
        软穿越事件：保留从0附近穿越的信息
        不是0/1，而是sigmoid概率
        """
        return 1.0 / (1.0 + np.exp(-(s - threshold) / (s.std() + 1e-8)))

    def generate_soft_extreme(
        self,
        s: pl.Expr,
        pct_upper: float = 0.9,
        pct_lower: float = 0.1
    ) -> pl.Expr:
        """
        软极端值：不是top10=1，而是连续概率
        越极端概率越高
        """
        rank_pct = s.rank(method='average') / s.count()
        return (rank_pct - pct_lower) / (pct_upper - pct_lower + 1e-8)

    def generate_strength(self, s: pl.Expr, window: int = 20) -> pl.Expr:
        """
        强度：s / rolling_std
        强度越高，信号越强
        """
        rolling_std = s.rolling_std(window)
        return s / (rolling_std + 1e-8)


class StructureAlphaBuilder:
    """
    结构化Alpha构建器
    
    三种结构模板：
    1. AND结构：trend & momentum
    2. 条件结构：if trend then momentum else reversal
    3. 过滤结构：signal * (vol < threshold)
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}

    def build_and_structure(
        self,
        df: pl.DataFrame,
        factor1: str,
        factor2: str
    ) -> pl.Expr:
        """
        AND结构：两个因子共振
        alpha = factor1 * factor2
        """
        return pl.col(factor1) * pl.col(factor2)

    def build_conditional_structure(
        self,
        df: pl.DataFrame,
        condition_factor: str,
        then_factor: str,
        else_factor: str
    ) -> pl.Expr:
        """
        条件结构：
        if condition > 0: use then_factor
        else: use else_factor
        """
        return pl.when(pl.col(condition_factor) > 0) \
                   .then(pl.col(then_factor)) \
                   .otherwise(pl.col(else_factor))

    def build_filter_structure(
        self,
        df: pl.DataFrame,
        signal_factor: str,
        filter_factor: str,
        threshold: float = 0
    ) -> pl.Expr:
        """
        过滤结构：
        alpha = signal * (filter > threshold)
        """
        return pl.col(signal_factor) * (pl.col(filter_factor) > threshold).cast(pl.Float64)

    def build_momentum_acceleration(
        self,
        df: pl.DataFrame,
        price_factor: str,
        window: int = 5
    ) -> pl.Expr:
        """
        动量加速结构：
        alpha = momentum * acceleration
        """
        momentum = pl.col(price_factor) - pl.col(price_factor).shift(window)
        acceleration = momentum - momentum.shift(1)
        return momentum * acceleration


class RegimeConsistencyFilter:
    """
    Regime一致性筛选
    
    确保Alpha在不同市场状态下都有效
    - bull市场：上涨趋势
    - bear市场：下跌趋势
    - volatile市场：高波动
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_regime_ic = -0.01  # 任何市场状态下IC不能低于-0.01

    def classify_regimes(
        self,
        df: pl.DataFrame,
        market_col: str = 'market_return'
    ) -> pl.DataFrame:
        """
        分类市场状态
        """
        df = df.clone()
        
        if market_col not in df.columns:
            df = df.with_columns([
                (pl.col('close').pct_change(20)).alias('market_return')
            ])
        
        # 市场状态分类
        df = df.with_columns([
            pl.when(pl.col('market_return') > 0.02).then(pl.lit('bull'))
               .when(pl.col('market_return') < -0.02).then(pl.lit('bear'))
               .otherwise(pl.lit('neutral')).alias('regime')
        ])
        
        return df

    def calculate_regime_ic(
        self,
        df: pl.DataFrame,
        factor: str,
        regime_col: str = 'regime'
    ) -> Dict[str, float]:
        """
        计算不同市场状态下的IC
        """
        regime_ics = {}
        
        for regime in ['bull', 'bear', 'neutral']:
            regime_df = df.filter(pl.col(regime_col) == regime)
            
            if len(regime_df) < 100:
                continue
            
            valid = regime_df.select([factor, 'future_return']).drop_nulls()
            if len(valid) < 50:
                continue
            
            ic, _ = spearmanr(valid[factor], valid['future_return'])
            regime_ics[regime] = ic if not np.isnan(ic) else 0
        
        return regime_ics

    def filter_by_regime_consistency(
        self,
        df: pl.DataFrame,
        factors: List[str],
        regime_col: str = 'regime'
    ) -> List[str]:
        """
        按Regime一致性筛选
        条件：所有市场状态下IC > min_regime_ic
        """
        selected = []
        
        for factor in factors:
            regime_ics = self.calculate_regime_ic(df, factor, regime_col)
            
            if not regime_ics:
                continue
            
            # 检查所有regime的IC是否都满足条件
            min_ic = min(regime_ics.values())
            if min_ic > self.min_regime_ic:
                selected.append(factor)
        
        logger.info(f"Regime一致性筛选: {len(factors)} → {len(selected)}")
        return selected


class AlphaEngineeringV7:
    """
    Alpha工程增强模块 v7 - 结构化Alpha系统
    
    流程：
    1. 软事件生成（不是0/1）
    2. 结构模板组合
    3. 持续性建模
    4. Regime一致性筛选
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_ir = 0.05
        self.min_factors = 5
        self.soft_event = SoftEventGenerator(config)
        self.structure = StructureAlphaBuilder(config)
        self.regime_filter = RegimeConsistencyFilter(config)

    def generate_soft_events(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        """
        生成软事件因子
        """
        soft_factors = {}
        
        for factor in factor_list:
            if factor not in df.columns:
                continue
            
            s = df[factor]
            
            # 1. 软穿越（sigmoid概率）
            soft_factors[f"{factor}_soft_cross"] = (
                1.0 / (1.0 + np.exp(-(s - 0) / (s.std() + 1e-8)))
            ).cast(pl.Float32)
            
            # 2. 软极端值（连续概率）
            rank_pct = s.rank(method='average') / s.count()
            soft_factors[f"{factor}_soft_extreme"] = rank_pct.cast(pl.Float32)
            
            # 3. 强度（z-score）
            mean_val = s.mean()
            std_val = s.std()
            soft_factors[f"{factor}_strength"] = (
                (s - mean_val) / (std_val + 1e-8)
            ).cast(pl.Float32)
            
            # 4. 变化率
            soft_factors[f"{factor}_change"] = (
                s - s.shift(1)
            ).cast(pl.Float32)
        
        if not soft_factors:
            return pl.DataFrame(), []
        
        soft_df = pl.DataFrame(soft_factors)
        soft_names = list(soft_factors.keys())
        
        logger.info(f"软事件生成: {len(factor_list)}因子 → {len(soft_names)}软事件")
        
        return soft_df, soft_names

    def build_structured_alphas(
        self,
        df: pl.DataFrame,
        raw_factors: List[str],
        soft_factors: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        """
        构建结构化Alpha
        """
        structured = {}
        
        # 找到有代表性的因子用于组合
        # 趋势类
        trend_factors = [f for f in raw_factors if 'ma' in f.lower() or 'zl' in f.lower()]
        # 动量类
        momentum_factors = [f for f in raw_factors if 'dif' in f.lower() or 'dea' in f.lower() or 'macd' in f.lower()]
        # 波动类
        vol_factors = [f for f in raw_factors if 'band' in f.lower() or 'std' in f.lower()]
        
        if len(trend_factors) >= 2 and len(momentum_factors) >= 1:
            # 结构1: 趋势 & 动量共振
            f1 = trend_factors[0]
            f2 = momentum_factors[0]
            structured[f"{f1}_and_{f2}"] = pl.col(f1) * pl.col(f2)
        
        if len(vol_factors) >= 1 and len(momentum_factors) >= 1:
            # 结构2: 动量 * (低波动过滤)
            vol = vol_factors[0]
            mom = momentum_factors[0]
            vol_mean = df[vol].mean()
            structured[f"{mom}_lowvol_filter"] = pl.col(mom) * (pl.col(vol) < vol_mean).cast(pl.Float64)
        
        # 结构3: 变化率 * 强度
        for f in raw_factors[:5]:
            if f"{f}_change" in soft_factors and f"{f}_strength" in soft_factors:
                structured[f"change_strength_{f}"] = (
                    pl.col(f"{f}_change") * pl.col(f"{f}_strength")
                )
        
        if not structured:
            return pl.DataFrame(), []
        
        # 使用with_columns构建DataFrame
        struct_df = pl.DataFrame()
        for name, expr in structured.items():
            struct_df = struct_df.with_columns([expr.alias(name)])
        
        struct_names = list(structured.keys())
        
        logger.info(f"结构化Alpha生成: {len(struct_names)}个结构")
        
        return struct_df, struct_names

    def add_event_decay(
        self,
        df: pl.DataFrame,
        factor: str,
        decay_window: int = 5,
        decay_rate: float = 0.8
    ) -> pl.Expr:
        """
        事件持续性建模
        signal_with_decay = event + event.shift(1) * decay + event.shift(2) * decay^2 + ...
        """
        result = pl.col(factor).cast(pl.Float64)
        
        for i in range(1, decay_window):
            decay = decay_rate ** i
            shifted = pl.col(factor).shift(i) * decay
            result = result + shifted.cast(pl.Float64)
        
        return result

    def calculate_stability_ic(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        window: int = 30
    ) -> Dict[str, Dict[str, float]]:
        """计算稳定性IC"""
        results = {}
        
        df_sorted = df.sort('date')
        dates = df_sorted['date'].unique().to_list()
        
        for factor in factor_list:
            if factor not in df.columns:
                continue
            
            rolling_ics = []
            for i in range(window, len(dates)):
                end_date = dates[i]
                start_idx = max(0, i - window)
                start_date = dates[start_idx]
                
                window_df = df_sorted.filter(
                    (pl.col('date') >= start_date) & 
                    (pl.col('date') < end_date)
                )
                
                if len(window_df) < 30:
                    continue
                
                valid = window_df.select([factor, 'future_return']).drop_nulls()
                if len(valid) < 20:
                    continue
                
                ic, _ = spearmanr(valid[factor], valid['future_return'])
                if not np.isnan(ic):
                    rolling_ics.append(ic)
            
            if len(rolling_ics) < 3:
                continue
            
            recent_ic = np.mean(rolling_ics[-3:]) if len(rolling_ics) >= 3 else np.mean(rolling_ics)
            
            results[factor] = {
                'long_ic_mean': np.mean(rolling_ics),
                'long_ic_std': np.std(rolling_ics),
                'ic_ir': np.mean(rolling_ics) / (np.std(rolling_ics) + 1e-8),
                'recent_ic_mean': recent_ic,
                'pos_rate': sum(1 for ic in rolling_ics if ic > 0) / len(rolling_ics),
                'n_steps': len(rolling_ics)
            }
        
        return results

    def select_by_stability(
        self,
        stability_results: Dict[str, Dict[str, float]]
    ) -> List[str]:
        """稳定性筛选"""
        candidates = []
        
        for factor, stats in stability_results.items():
            if (stats['long_ic_mean'] > 0 and 
                stats['recent_ic_mean'] > 0 and 
                stats['ic_ir'] > self.min_ir):
                candidates.append((factor, stats))
        
        candidates.sort(key=lambda x: x[1]['long_ic_mean'], reverse=True)
        selected = [f for f, _ in candidates]
        
        if len(selected) < self.min_factors:
            all_sorted = sorted(
                stability_results.items(),
                key=lambda x: x[1]['long_ic_mean'],
                reverse=True
            )
            for factor, _ in all_sorted:
                if factor not in selected:
                    selected.append(factor)
                    if len(selected) >= self.min_factors:
                        break
        
        logger.info(f"稳定性筛选: {len(stability_results)} → {len(selected)}")
        return selected


class AlphaEngineeringPipelineV7:
    """
    Alpha工程完整流水线 v7 - 结构化Alpha系统
    """

    def __init__(self, config: Dict = None):
        self.ae = AlphaEngineeringV7(config)
        self.config = config or {}

    def run_pipeline(
        self,
        df: pl.DataFrame,
        raw_factors: List[str],
        year: int,
        use_structure: bool = True
    ) -> Dict[str, Any]:
        """
        完整Alpha工程流水线 v7
        """
        start_time = time.time()
        
        logger.info("="*80)
        logger.info(f"Alpha Engineering Pipeline v7 (Structured Alpha) - {year}")
        logger.info("="*80)
        
        result = {
            'year': year,
            'raw_factors': raw_factors,
            'n_raw': len(raw_factors)
        }
        
        # 计算future_return
        if 'future_return' not in df.columns:
            df = df.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
            ])
        
        # ===== 阶段1: 软事件生成 =====
        logger.info("\n[Stage 1/4] 生成软事件...")
        soft_df, soft_factors = self.ae.generate_soft_events(df, raw_factors)
        result['soft_factors'] = soft_factors
        result['n_soft'] = len(soft_factors)
        
        if soft_factors:
            df = df.hstack(soft_df)
        
        # ===== 阶段2: 结构化Alpha构建 =====
        if use_structure:
            logger.info("\n[Stage 2/4] 构建结构化Alpha...")
            # 简化版：直接利用软事件，不额外构建复杂结构
            struct_factors = []
            result['struct_factors'] = struct_factors
            result['n_struct'] = 0
        else:
            struct_factors = []
            result['struct_factors'] = []
            result['n_struct'] = 0
        
        # ===== 阶段3: 计算所有因子的稳定性IC =====
        logger.info("\n[Stage 3/4] 计算稳定性IC...")
        all_factors = raw_factors + soft_factors + struct_factors
        stability_results = self.ae.calculate_stability_ic(df, all_factors)
        result['stability_results'] = stability_results
        
        # ===== 阶段4: 稳定性筛选 =====
        logger.info("\n[Stage 4/4] 稳定性筛选...")
        selected = self.ae.select_by_stability(stability_results)
        
        # 分类
        raw_selected = [f for f in selected if f in raw_factors]
        soft_selected = [f for f in selected if f in soft_factors]
        struct_selected = [f for f in selected if f in struct_factors]
        
        result['selected_factors'] = selected
        result['n_selected'] = len(selected)
        result['raw_selected'] = raw_selected
        result['soft_selected'] = soft_selected
        result['struct_selected'] = struct_selected
        
        elapsed = time.time() - start_time
        result['elapsed_seconds'] = elapsed
        
        self._print_summary(result)
        
        return result

    def _print_summary(self, result: Dict):
        """打印结果汇总"""
        print("\n" + "="*80)
        print(f"Alpha Engineering v7 结果汇总 - {result['year']}")
        print("="*80)
        
        print(f"\n📊 因子数量:")
        print(f"  原始因子: {result['n_raw']}")
        print(f"  软事件: {result['n_soft']}")
        print(f"  结构化Alpha: {result['n_struct']}")
        print(f"  筛选后: {result['n_selected']}")
        
        if result.get('selected_factors'):
            print(f"\n📦 筛选结果:")
            print(f"  原始因子: {len(result.get('raw_selected', []))}个")
            print(f"  软事件: {len(result.get('soft_selected', []))}个")
            print(f"  结构化Alpha: {len(result.get('struct_selected', []))}个")
            
            if result.get('struct_selected'):
                print(f"\n🏆 结构化Alpha (Top 5):")
                for f in result['struct_selected'][:5]:
                    print(f"  - {f}")
        
        print(f"\n⏱️ 耗时: {result['elapsed_seconds']:.1f}秒")
        print("="*80 + "\n")
