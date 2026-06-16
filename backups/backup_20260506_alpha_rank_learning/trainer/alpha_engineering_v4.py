"""
Alpha Engineering v4 - 稳定性筛选 + 市场感知

核心改进：
1. 稳定性筛选：IR_IC = mean(IC) / std(IC)
2. 近期IC > 0 条件（不过时）
3. 市场状态变量
4. 因子分组 + 动态权重
5. WF内闭环筛选
"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple, Optional, Any
from scipy.stats import spearmanr
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_engineering_v4')


class AlphaEngineeringV4:
    """Alpha工程增强模块 v4"""

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_ir = 0.05  # 放宽IR阈值
        self.recent_window = 3  # 最近3个月
        self.min_factors = 5  # 最少保留5个因子

    def calculate_stability_ic(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        window: int = 60
    ) -> Dict[str, Dict[str, float]]:
        """
        计算稳定性IC（核心改进！）
        
        筛选条件：
        1. long_IC_mean > 0
        2. recent_IC_mean > 0（关键！不过时）
        3. IC_IR > 0.2
        """
        results = {}
        
        for factor in factor_list:
            if factor not in df.columns:
                continue
            
            df_sorted = df.sort('date')
            dates = df_sorted['date'].unique()
            
            rolling_ics = []
            for i in range(window, len(dates)):
                start_date = dates[i - window]
                end_date = dates[i]
                
                window_df = df_sorted.filter(
                    (pl.col('date') >= start_date) & 
                    (pl.col('date') < end_date)
                )
                
                if len(window_df) < 50:
                    continue
                
                valid = window_df.select([factor, 'future_return']).drop_nulls()
                if len(valid) < 30:
                    continue
                
                ic, _ = spearmanr(valid[factor], valid['future_return'])
                if not np.isnan(ic):
                    rolling_ics.append(ic)
            
            if len(rolling_ics) < 5:
                continue
            
            long_ic_mean = np.mean(rolling_ics)
            long_ic_std = np.std(rolling_ics)
            ic_ir = long_ic_mean / long_ic_std if long_ic_std > 0 else 0
            
            recent_ic_mean = np.mean(rolling_ics[-self.recent_window:]) if len(rolling_ics) >= self.recent_window else long_ic_mean
            pos_rate = sum(1 for ic in rolling_ics if ic > 0) / len(rolling_ics)
            
            results[factor] = {
                'long_ic_mean': long_ic_mean,
                'long_ic_std': long_ic_std,
                'ic_ir': ic_ir,
                'recent_ic_mean': recent_ic_mean,
                'pos_rate': pos_rate,
                'n_steps': len(rolling_ics),
                'all_ics': rolling_ics
            }
        
        return results

    def select_by_stability(
        self,
        stability_results: Dict[str, Dict[str, float]]
    ) -> List[str]:
        """
        稳定性筛选（核心改进！）
        
        条件：
        1. long_IC_mean > 0
        2. recent_IC_mean > 0（关键！）
        3. IC_IR > min_ir
        
        如果筛选后因子数 < min_factors，则只保留long_IC最高的因子
        """
        candidates = []
        
        for factor, stats in stability_results.items():
            long_ic = stats['long_ic_mean']
            recent_ic = stats['recent_ic_mean']
            ic_ir = stats['ic_ir']
            
            # 稳定性三条件
            if long_ic > 0 and recent_ic > 0 and ic_ir > self.min_ir:
                candidates.append((factor, stats))
        
        # 按long_ic排序
        candidates.sort(key=lambda x: x[1]['long_ic_mean'], reverse=True)
        
        selected = [f for f, _ in candidates]
        
        # 如果筛选后因子数 < min_factors，添加更多因子
        if len(selected) < self.min_factors:
            logger.warning(f"稳定性筛选后只有{len(selected)}个因子，添加更多...")
            # 按long_ic排序，添加IC最高的因子直到达到min_factors
            all_sorted = sorted(
                stability_results.items(),
                key=lambda x: x[1]['long_ic_mean'],
                reverse=True
            )
            for factor, stats in all_sorted:
                if factor not in selected:
                    selected.append(factor)
                    if len(selected) >= self.min_factors:
                        break
        
        logger.info(f"稳定性筛选: {len(stability_results)} → {len(selected)}")
        
        if selected:
            for f in selected[:10]:  # 只打印前10个
                if f in stability_results:
                    s = stability_results[f]
                    logger.info(f"  ✓ {f}: long={s['long_ic_mean']:.4f}, "
                              f"recent={s['recent_ic_mean']:.4f}, "
                              f"IR={s['ic_ir']:.4f}")
        
        return selected

    def detect_market_regime(
        self,
        df: pl.DataFrame
    ) -> Dict[str, Any]:
        """
        检测市场状态（趋势/震荡）
        
        使用：
        - MA20 vs MA60 趋势
        - 波动率
        """
        if len(df) < 60:
            return {'trend': 'unknown', 'volatility': 'unknown'}
        
        # 按日期计算市场收益
        market_return = df.group_by('date').agg([
            ((pl.col('close').last() / pl.col('close').first() - 1) / 
             (pl.col('close').first().count())).mean().alias('daily_return')
        ])
        
        if len(market_return) < 60:
            return {'trend': 'unknown', 'volatility': 'unknown'}
        
        returns = market_return['daily_return'].to_numpy()
        returns = returns[~np.isnan(returns)]
        
        if len(returns) < 30:
            return {'trend': 'unknown', 'volatility': 'unknown'}
        
        # 趋势判断：MA20 > MA60 → 趋势市场
        ma20 = np.mean(returns[-20:]) if len(returns) >= 20 else np.mean(returns)
        ma60 = np.mean(returns[-60:]) if len(returns) >= 60 else np.mean(returns)
        
        trend = 'up' if ma20 > ma60 else 'down'
        
        # 波动率判断
        vol = np.std(returns)
        vol_percentile = 0.5  # 简化
        
        return {
            'trend': trend,
            'ma20': ma20,
            'ma60': ma60,
            'volatility': vol,
            'trend_strength': abs(ma20 - ma60) / (vol + 1e-8)
        }

    def get_layer_weights(
        self,
        market_regime: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        根据市场状态动态调整因子层权重
        """
        trend = market_regime.get('trend', 'unknown')
        
        # 基础权重
        weights = {
            'trend': 0.3,
            'reversal': 0.3,
            'volatility': 0.2,
            'liquidity': 0.1,
            'momentum': 0.1
        }
        
        # 根据市场状态调整
        if trend == 'up':
            # 趋势市场：增加趋势和动量权重
            weights['trend'] = 0.4
            weights['momentum'] = 0.25
            weights['reversal'] = 0.15
        elif trend == 'down':
            # 下跌市场：增加反转权重
            weights['reversal'] = 0.4
            weights['volatility'] = 0.25
            weights['trend'] = 0.15
        
        return weights

    def calculate_layer_ic_weights(
        self,
        layers: Dict[str, List[str]],
        stability_results: Dict[str, Dict[str, float]]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        计算分层IC权重
        """
        layer_weights = {}
        factor_weights = {}
        
        for layer_name, factors in layers.items():
            if not factors:
                continue
            
            # 该层所有因子的平均IC
            layer_ics = []
            for f in factors:
                if f in stability_results:
                    layer_ics.append(stability_results[f]['long_ic_mean'])
            
            if layer_ics:
                layer_ic = np.mean(layer_ics)
                layer_weights[layer_name] = layer_ic
                
                # 该层内因子按IC权重分配
                for f in factors:
                    if f in stability_results:
                        factor_ic = stability_results[f]['long_ic_mean']
                        factor_weights[f] = factor_ic
        
        # 归一化
        total = sum(factor_weights.values())
        if total > 0:
            factor_weights = {k: v / total for k, v in factor_weights.items()}
        
        return layer_weights, factor_weights

    def layer_factors(self, factor_list: List[str]) -> Dict[str, List[str]]:
        """因子分层"""
        layers = {
            'trend': [],
            'reversal': [],
            'volatility': [],
            'liquidity': [],
            'momentum': [],
            'other': []
        }
        
        factor_categories = {
            'trend': ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135', 'zl1', 'zl2', 'zl3', 'zl6', 'zl12'],
            'reversal': ['rsi1', 'rsi2', 'rsi3', 'kdj', 'cci', 'psy', 'br', 'ar'],
            'volatility': ['band_width', 'atr', 'std', 'mb', 'ub', 'lb'],
            'liquidity': ['vol', 'mavol5', 'mavol35', 'vr', 'adtm', 'amount'],
            'momentum': ['dif', 'dea', 'macd', 'mtm', 'mtmma', 'pdi', 'mdi', 'adx'],
        }
        
        for factor in factor_list:
            assigned = False
            for layer_name, layer_factors in factor_categories.items():
                if factor in layer_factors:
                    layers[layer_name].append(factor)
                    assigned = True
                    break
            if not assigned:
                layers['other'].append(factor)
        
        for layer_name, factors in layers.items():
            if factors:
                logger.info(f"  {layer_name}: {factors}")
        
        return layers


class AlphaEngineeringPipelineV4:
    """Alpha工程完整流水线 v4"""

    def __init__(self, config: Dict = None):
        self.ae = AlphaEngineeringV4(config)
        self.config = config or {}

    def run_pipeline(
        self,
        df: pl.DataFrame,
        original_factors: List[str],
        use_stability: bool = True
    ) -> Dict[str, Any]:
        """
        完整Alpha工程流水线 v4
        
        核心改进：
        1. 稳定性筛选（IR + recent_IC > 0）
        2. 市场状态检测
        3. 动态权重
        """
        logger.info("="*80)
        logger.info("Alpha Engineering Pipeline v4 (Stability-based)")
        logger.info("="*80)
        
        result = {
            'original_factors': original_factors,
            'n_original': len(original_factors)
        }
        
        # Step 0: 计算future_return
        if 'future_return' not in df.columns:
            df = df.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
            ])
        
        # Step 1: 稳定性IC计算
        logger.info("\n[Step 1/4] 计算稳定性IC...")
        stability_results = self.ae.calculate_stability_ic(df, original_factors)
        result['stability_results'] = stability_results
        
        logger.info(f"  计算了 {len(stability_results)} 个因子的稳定性IC")
        
        # Step 2: 稳定性筛选
        logger.info("\n[Step 2/4] 稳定性筛选...")
        if use_stability:
            selected_factors = self.ae.select_by_stability(stability_results)
        else:
            selected_factors = original_factors
        
        if not selected_factors:
            logger.warning("稳定性筛选后无因子，使用原始因子")
            selected_factors = original_factors
        
        result['selected_factors'] = selected_factors
        result['n_selected'] = len(selected_factors)
        
        # Step 3: 因子分层
        logger.info("\n[Step 3/4] 因子分层...")
        layers = self.ae.layer_factors(selected_factors)
        result['layers'] = layers
        
        # Step 4: 市场状态 + 动态权重
        logger.info("\n[Step 4/4] 市场状态检测 + 动态权重...")
        market_regime = self.ae.detect_market_regime(df)
        result['market_regime'] = market_regime
        
        logger.info(f"  市场状态: {market_regime}")
        
        layer_weights, factor_weights = self.ae.calculate_layer_ic_weights(
            layers, stability_results
        )
        result['layer_weights'] = layer_weights
        result['factor_weights'] = factor_weights
        
        # 计算最终Alpha IC
        if factor_weights:
            valid_df = df.filter(pl.col('future_return').is_not_null())
            for f in factor_weights:
                if f in valid_df.columns:
                    valid_df = valid_df.filter(pl.col(f).is_not_null())
            
            if len(valid_df) > 100:
                alpha_vals = np.zeros(len(valid_df))
                for f, w in factor_weights.items():
                    if f in valid_df.columns:
                        alpha_vals += valid_df[f].to_numpy() * w
                
                future_ret = valid_df['future_return'].to_numpy()
                valid_mask = np.isfinite(alpha_vals) & np.isfinite(future_ret)
                
                if valid_mask.sum() > 100:
                    final_ic, pval = spearmanr(alpha_vals[valid_mask], future_ret[valid_mask])
                    result['final_alpha_ic'] = final_ic if not np.isnan(final_ic) else 0
                    result['final_alpha_pval'] = pval
        
        self._print_summary(result)
        
        return result

    def _print_summary(self, result: Dict):
        """打印流水线结果汇总"""
        print("\n" + "="*80)
        print("Alpha Engineering v4 结果汇总")
        print("="*80)
        
        print(f"\n📊 因子数量变化:")
        print(f"  原始因子: {result['n_original']}")
        print(f"  筛选后: {result['n_selected']}")
        
        if 'market_regime' in result:
            mr = result['market_regime']
            print(f"\n📈 市场状态:")
            print(f"  趋势: {mr.get('trend', 'unknown')}")
            print(f"  MA20: {mr.get('ma20', 0):.6f}")
            print(f"  MA60: {mr.get('ma60', 0):.6f}")
        
        if 'layer_weights' in result:
            print(f"\n⚖️ 分层权重:")
            for layer, weight in result['layer_weights'].items():
                print(f"  {layer}: {weight:.4f}")
        
        if 'factor_weights' in result and result['factor_weights']:
            print(f"\n🏆 因子权重 (Top 10):")
            sorted_weights = sorted(
                result['factor_weights'].items(), 
                key=lambda x: abs(x[1]), 
                reverse=True
            )
            for i, (factor, weight) in enumerate(sorted_weights[:10], 1):
                print(f"  {i:2d}. {factor:12s}: {weight:.4f}")
        
        if 'final_alpha_ic' in result:
            print(f"\n🎯 最终Alpha IC: {result['final_alpha_ic']:.4f}")
        
        print("="*80 + "\n")
