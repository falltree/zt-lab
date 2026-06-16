"""
Alpha Engineering 增强模块 v3

工业级因子处理流程：
1. 因子预处理（去极值 + rank/zscore + 行业中性）
2. 因子去冗余（相关性分析 + 聚类）
3. 因子分层（趋势/反转/波动/流动性）
4. 滚动IC筛选
5. IC加权组合
"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple, Optional, Any
from sklearn.cluster import KMeans
from scipy.stats import spearmanr
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_engineering')


class AlphaEngineering:
    """Alpha工程增强模块"""

    # 因子分层定义
    FACTOR_LAYERS = {
        'trend': ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135', 'zl1', 'zl2', 'zl3', 'zl6', 'zl12'],
        'reversal': ['rsi1', 'rsi2', 'rsi3', 'kdj', 'cci', 'psy', 'br', 'ar'],
        'volatility': ['band_width', 'atr', 'std', 'mb', 'ub', 'lb'],
        'liquidity': ['vol', 'mavol5', 'mavol35', 'vr', 'adtm', 'amount'],
        'momentum': ['dif', 'dea', 'macd', 'mtm', 'mtmma', 'pdi', 'mdi', 'adx'],
        'pressure': ['cr', 'vr']
    }

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.ic_threshold = self.config.get('trainer', {}).get('ic_threshold', 0.01)
        self.corr_threshold = 0.8
        self.n_clusters = 15

    def preprocess_factors(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        method: str = 'rank'
    ) -> pl.DataFrame:
        """
        因子预处理（必须按日期横截面处理）
        
        Args:
            df: 数据
            factor_list: 因子列表
            method: 'rank' 或 'zscore'
        """
        df = df.clone()
        
        # 保留必要列
        keep_cols = ['date', 'symbol_index', 'stock_code', 'future_return', 'industry', 'close']
        
        # 1. 去极值（winsorize）
        df = self._winsorize(df, factor_list)
        
        # 2. 标准化（rank 或 zscore）
        if method == 'rank':
            df = self._rank_normalize(df, factor_list)
        else:
            df = self._zscore_normalize(df, factor_list)
        
        # 3. 行业中性化（如果有行业信息）
        df = self._industry_neutralize(df, factor_list)
        
        return df

    def _winsorize(self, df: pl.DataFrame, factor_list: List[str]) -> pl.DataFrame:
        """去极值（按日期分组）"""
        winsorize_cols = []
        
        for factor in factor_list:
            if factor in df.columns:
                winsorize_cols.append(factor)
        
        if not winsorize_cols:
            return df
        
        # 按日期分组去极值
        df = df.with_columns([
            pl.col(factor).clip(-3, 3).over('date').alias(factor)
            for factor in winsorize_cols
        ])
        
        return df

    def _rank_normalize(self, df: pl.DataFrame, factor_list: List[str]) -> pl.DataFrame:
        """Rank标准化（横截面）- 创建新列"""
        rank_exprs = []
        for factor in factor_list:
            if factor in df.columns:
                # 横截面rank - 使用新列名
                rank_expr = pl.col(factor).rank(method='average').over('date').alias(factor)
                rank_exprs.append(rank_expr)
        
        if rank_exprs:
            df = df.with_columns(rank_exprs)
        
        return df

    def _zscore_normalize(self, df: pl.DataFrame, factor_list: List[str]) -> pl.DataFrame:
        """Zscore标准化（横截面）"""
        for factor in factor_list:
            if factor in df.columns:
                mean_expr = pl.col(factor).mean().over('date')
                std_expr = pl.col(factor).std().over('date')
                df = df.with_columns([
                    ((pl.col(factor) - mean_expr) / (std_expr + 1e-8)).alias(factor)
                ])
        
        return df

    def _industry_neutralize(self, df: pl.DataFrame, factor_list: List[str]) -> pl.DataFrame:
        """行业中性化"""
        if 'industry' not in df.columns:
            return df
        
        # 按行业分组，去除行业影响
        for factor in factor_list:
            if factor in df.columns:
                industry_mean = pl.col(factor).mean().over('industry', 'date')
                df = df.with_columns([
                    (pl.col(factor) - industry_mean).alias(factor)
                ])
        
        return df

    def remove_redundant_factors(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        method: str = 'correlation'
    ) -> List[str]:
        """
        因子去冗余
        
        方法一：相关性分析（删除 corr > 0.8 的因子）
        方法二：聚类去重（推荐）
        """
        if method == 'correlation':
            return self._remove_by_correlation(df, factor_list)
        else:
            return self._remove_by_clustering(df, factor_list)

    def _remove_by_correlation(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> List[str]:
        """方法一：基于相关性去冗余"""
        # 计算横截面相关性矩阵
        sample_df = df.select(factor_list).drop_nulls()
        
        if len(sample_df) < 100:
            logger.warning("数据不足，使用全部因子")
            return factor_list
        
        # 计算spearman相关矩阵
        corr_matrix = np.zeros((len(factor_list), len(factor_list)))
        for i, f1 in enumerate(factor_list):
            for j, f2 in enumerate(factor_list):
                if i == j:
                    corr_matrix[i, j] = 1.0
                else:
                    valid = sample_df.select([f1, f2]).drop_nulls()
                    if len(valid) > 50:
                        corr, _ = spearmanr(valid[f1], valid[f2])
                        corr_matrix[i, j] = abs(corr) if not np.isnan(corr) else 0
        
        # 贪婪删除高相关因子
        selected = list(range(len(factor_list)))
        to_remove = set()
        
        for i in range(len(factor_list)):
            for j in range(i + 1, len(factor_list)):
                if corr_matrix[i, j] > self.corr_threshold:
                    # 删除IC较低的那个
                    ic_i = abs(self._calc_simple_ic(sample_df, factor_list[i]))
                    ic_j = abs(self._calc_simple_ic(sample_df, factor_list[j]))
                    
                    if ic_i < ic_j:
                        to_remove.add(i)
                    else:
                        to_remove.add(j)
        
        selected = [i for i in selected if i not in to_remove]
        result = [factor_list[i] for i in selected]
        
        logger.info(f"相关性去冗余: {len(factor_list)} → {len(result)}")
        return result

    def _remove_by_clustering(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> List[str]:
        """方法二：基于聚类去冗余（推荐）"""
        sample_df = df.select(factor_list).drop_nulls()
        
        if len(sample_df) < 100:
            logger.warning("数据不足，使用全部因子")
            return factor_list
        
        # 计算相关矩阵
        n = len(factor_list)
        corr_matrix = np.zeros((n, n))
        ic_scores = np.zeros(n)
        
        for i, f1 in enumerate(factor_list):
            ic_scores[i] = abs(self._calc_simple_ic(sample_df, f1))
            for j, f2 in enumerate(factor_list):
                if i == j:
                    corr_matrix[i, j] = 0
                else:
                    valid = sample_df.select([f1, f2]).drop_nulls()
                    if len(valid) > 50:
                        corr, _ = spearmanr(valid[f1], valid[f2])
                        corr_matrix[i, j] = abs(corr) if not np.isnan(corr) else 0
        
        # 转换为距离矩阵
        dist_matrix = 1 - corr_matrix
        
        # KMeans聚类
        n_clusters = min(self.n_clusters, len(factor_list) // 2)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(dist_matrix)
        
        # 每个簇保留IC最高的因子
        selected = []
        for c in range(n_clusters):
            cluster_factors = [factor_list[i] for i in range(n) if clusters[i] == c]
            cluster_ics = [ic_scores[factor_list.index(f)] for f in cluster_factors]
            
            if cluster_factors:
                best_idx = np.argmax(cluster_ics)
                selected.append(cluster_factors[best_idx])
        
        logger.info(f"聚类去冗余: {len(factor_list)} → {len(selected)}")
        return selected

    def _calc_simple_ic(self, df: pl.DataFrame, factor: str) -> float:
        """计算简单IC"""
        if 'future_return' not in df.columns or factor not in df.columns:
            return 0
        
        valid = df.select([factor, 'future_return']).drop_nulls()
        if len(valid) < 50:
            return 0
        
        ic, _ = spearmanr(valid[factor], valid['future_return'])
        return ic if not np.isnan(ic) else 0

    def layer_factors(self, factor_list: List[str]) -> Dict[str, List[str]]:
        """因子分层"""
        layers = {name: [] for name in self.FACTOR_LAYERS.keys()}
        layers['other'] = []
        
        for factor in factor_list:
            assigned = False
            for layer_name, layer_factors in self.FACTOR_LAYERS.items():
                if factor in layer_factors:
                    layers[layer_name].append(factor)
                    assigned = True
                    break
            
            if not assigned:
                layers['other'].append(factor)
        
        # 统计每层因子数
        for layer_name, factors in layers.items():
            if factors:
                logger.info(f"  {layer_name}: {len(factors)}个因子")
        
        return layers

    def calculate_rolling_ic(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        window: int = 60
    ) -> Dict[str, Dict[str, float]]:
        """
        计算滚动IC（关键！）
        
        Returns:
            Dict[str, Dict]: 每个因子的滚动IC统计
        """
        results = {}
        
        for factor in factor_list:
            if factor not in df.columns:
                continue
            
            # 按日期排序
            df_sorted = df.sort('date')
            
            rolling_ics = []
            dates = df_sorted['date'].unique()
            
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
            
            if rolling_ics:
                results[factor] = {
                    'mean_ic': np.mean(rolling_ics),
                    'std_ic': np.std(rolling_ics),
                    'pos_rate': sum(1 for ic in rolling_ics if ic > 0) / len(rolling_ics),
                    'n_steps': len(rolling_ics)
                }
        
        return results

    def select_by_rolling_ic(
        self,
        rolling_ic_results: Dict[str, Dict[str, float]],
        min_ic: float = 0.01,
        min_pos_rate: float = 0.52
    ) -> List[str]:
        """基于滚动IC筛选因子"""
        selected = []
        
        for factor, stats in rolling_ic_results.items():
            mean_ic = stats['mean_ic']
            pos_rate = stats['pos_rate']
            
            # 必须同时满足：平均IC > min_ic 且 正IC率 > min_pos_rate
            if abs(mean_ic) >= min_ic and pos_rate >= min_pos_rate:
                selected.append(factor)
        
        logger.info(f"滚动IC筛选: {len(rolling_ic_results)} → {len(selected)}")
        return selected

    def calculate_ic_weights(
        self,
        ic_results: Dict[str, float]
    ) -> Dict[str, float]:
        """计算IC加权权重"""
        if not ic_results:
            return {}
        
        # 使用IC的绝对值作为权重
        total = sum(abs(ic) for ic in ic_results.values())
        
        if total == 0:
            return {k: 1/len(ic_results) for k in ic_results.keys()}
        
        weights = {
            factor: abs(ic) / total 
            for factor, ic in ic_results.items()
        }
        
        return weights

    def calculate_layer_weights(
        self,
        layers: Dict[str, List[str]],
        ic_results: Dict[str, float]
    ) -> Dict[str, float]:
        """计算分层IC权重"""
        layer_weights = {}
        
        for layer_name, factors in layers.items():
            if not factors:
                continue
            
            # 该层所有因子的平均IC
            layer_ics = [abs(ic_results.get(f, 0)) for f in factors]
            layer_ic = np.mean(layer_ics) if layer_ics else 0
            
            # 该层的权重（按因子数平均）
            if layer_ic > 0:
                layer_weights[layer_name] = layer_ic / len(factors)
        
        # 归一化
        total = sum(layer_weights.values())
        if total > 0:
            layer_weights = {k: v/total for k, v in layer_weights.items()}
        
        return layer_weights

    def build_alpha(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        weights: Dict[str, float],
        layers: Dict[str, List[str]] = None
    ) -> pl.DataFrame:
        """
        构建Alpha组合
        
        方法：IC加权组合
        alpha = Σ (IC_i / Σ|IC|) * factor_i
        """
        df = df.clone()
        
        if weights:
            # IC加权组合
            total_ic = sum(abs(w) for w in weights.values())
            
            alpha_expr = None
            for factor in factor_list:
                if factor in df.columns and factor in weights:
                    weight = weights[factor] / total_ic if total_ic > 0 else 0
                    if alpha_expr is None:
                        alpha_expr = pl.col(factor) * weight
                    else:
                        alpha_expr = alpha_expr + pl.col(factor) * weight
            
            if alpha_expr is not None:
                df = df.with_columns([alpha_expr.alias('alpha')])
        else:
            # 简单平均
            n_factors = len(factor_list)
            alpha_expr = None
            for factor in factor_list:
                if factor in df.columns:
                    if alpha_expr is None:
                        alpha_expr = pl.col(factor) / n_factors
                    else:
                        alpha_expr = alpha_expr + pl.col(factor) / n_factors
            
            if alpha_expr is not None:
                df = df.with_columns([alpha_expr.alias('alpha')])
        
        return df


class AlphaEngineeringPipeline:
    """Alpha工程完整流水线"""

    def __init__(self, config: Dict = None):
        self.ae = AlphaEngineering(config)
        self.config = config or {}

    def run_pipeline(
        self,
        df: pl.DataFrame,
        original_factors: List[str],
        use_clustering: bool = True,
        preprocess_method: str = 'rank'
    ) -> Dict[str, Any]:
        """
        完整Alpha工程流水线
        
        步骤：
        1. 因子预处理（去极值 + 标准化 + 行业中性）
        2. 因子去冗余（聚类）
        3. 因子分层
        4. 滚动IC筛选
        5. IC加权组合
        """
        logger.info("="*80)
        logger.info("Alpha Engineering Pipeline v3")
        logger.info("="*80)
        
        result = {
            'original_factors': original_factors,
            'n_original': len(original_factors)
        }
        
        # Step 0: 计算future_return（如果不存在）
        if 'future_return' not in df.columns:
            df = df.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
            ])
        
        # Step 1: 预处理
        logger.info("\n[Step 1/5] 因子预处理...")
        df_processed = self.ae.preprocess_factors(df, original_factors, method=preprocess_method)
        result['df_processed'] = df_processed
        
        # Step 2: 去冗余
        logger.info("\n[Step 2/5] 因子去冗余...")
        method = 'clustering' if use_clustering else 'correlation'
        selected_factors = self.ae.remove_redundant_factors(
            df_processed, original_factors, method=method
        )
        result['selected_factors'] = selected_factors
        result['n_selected'] = len(selected_factors)
        
        if not selected_factors:
            logger.error("去冗余后无有效因子！")
            return result
        
        # Step 3: 分层
        logger.info("\n[Step 3/5] 因子分层...")
        layers = self.ae.layer_factors(selected_factors)
        result['layers'] = layers
        
        # Step 4: 滚动IC筛选
        logger.info("\n[Step 4/5] 滚动IC筛选...")
        rolling_ic = self.ae.calculate_rolling_ic(df_processed, selected_factors)
        result['rolling_ic'] = rolling_ic
        
        final_factors = self.ae.select_by_rolling_ic(rolling_ic)
        result['final_factors'] = final_factors
        result['n_final'] = len(final_factors)
        
        if not final_factors:
            logger.warning("滚动IC筛选后无因子，使用selected_factors")
            final_factors = selected_factors
            result['final_factors'] = final_factors
            result['n_final'] = len(final_factors)
        
        # Step 5: IC加权
        logger.info("\n[Step 5/5] IC加权组合...")
        ic_weights = self.ae.calculate_ic_weights(
            {f: rolling_ic.get(f, {}).get('mean_ic', 0) for f in final_factors}
        )
        result['ic_weights'] = ic_weights
        
        # 构建最终Alpha
        df_final = df_processed
        df_final = self.ae.build_alpha(df_final, final_factors, ic_weights)
        result['df_with_alpha'] = df_final
        
        # 计算最终Alpha的IC
        if 'alpha' in df_final.columns and 'future_return' in df_final.columns:
            valid = df_final.select(['alpha', 'future_return']).drop_nulls()
            if len(valid) > 100:
                final_ic, pval = spearmanr(valid['alpha'], valid['future_return'])
                result['final_alpha_ic'] = final_ic if not np.isnan(final_ic) else 0
                result['final_alpha_pval'] = pval
        
        self._print_summary(result)
        
        return result

    def _print_summary(self, result: Dict):
        """打印流水线结果汇总"""
        print("\n" + "="*80)
        print("Alpha Engineering Pipeline 结果汇总")
        print("="*80)
        
        print(f"\n📊 因子数量变化:")
        print(f"  原始因子: {result['n_original']}")
        print(f"  去冗余后: {result['n_selected']}")
        print(f"  最终筛选: {result['n_final']}")
        
        if 'layers' in result:
            print(f"\n📦 因子分层:")
            for layer, factors in result['layers'].items():
                if factors:
                    print(f"  {layer}: {factors}")
        
        if 'final_alpha_ic' in result:
            print(f"\n🎯 最终Alpha IC: {result['final_alpha_ic']:.4f} (p={result['final_alpha_pval']:.4f})")
        
        if 'ic_weights' in result and result['ic_weights']:
            print(f"\n⚖️ IC权重 (Top 10):")
            sorted_weights = sorted(result['ic_weights'].items(), key=lambda x: abs(x[1]), reverse=True)
            for i, (factor, weight) in enumerate(sorted_weights[:10], 1):
                print(f"  {i:2d}. {factor:12s}: {weight:.4f}")
        
        print("="*80 + "\n")
