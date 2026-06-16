"""
Alpha Engineering v5 - 高性能版本

核心优化：
1. 并行计算因子IC（多线程）
2. 采样计算（减少窗口数量）
3. 预计算缓存
4. 简化稳定性指标
"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.stats import spearmanr
from utils.logger import AlphaLogger
import pickle
from pathlib import Path

logger = AlphaLogger('alpha_engineering_v5')


class AlphaEngineeringV5:
    """
    Alpha工程增强模块 v5 - 高性能版本
    
    优化点：
    1. 并行计算因子IC
    2. 采样计算（减少窗口）
    3. 预计算缓存
    4. 简化稳定性指标
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_ir = 0.05
        self.min_factors = 5
        self.n_workers = 6  # 并行线程数

    def calculate_stability_ic_fast(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        window: int = 30,  # 减少窗口从60到30
        sample_ratio: float = 0.5  # 采样50%日期
    ) -> Dict[str, Dict[str, float]]:
        """
        快速计算稳定性IC（并行 + 采样）
        
        优化：
        1. 并行计算多因子
        2. 减少滚动窗口
        3. 采样计算
        """
        logger.info(f"开始快速计算稳定性IC: {len(factor_list)}个因子, "
                   f"窗口={window}, 采样={sample_ratio}")
        
        # 数据准备
        df_sorted = df.sort('date')
        dates = df_sorted['date'].unique().to_list()
        
        # 采样日期
        n_sample = max(int(len(dates) * sample_ratio), 10)
        sampled_indices = np.random.choice(len(dates), size=min(n_sample, len(dates)), replace=False)
        sampled_dates = sorted([dates[i] for i in sampled_indices])
        
        # 构建滚动窗口的结束日期
        window_ends = [d for d in sampled_dates]
        
        results = {}
        
        # 并行计算每个因子
        def compute_factor_ic(factor: str) -> tuple:
            if factor not in df.columns:
                return factor, None
            
            rolling_ics = []
            for end_date in window_ends:
                # 找到窗口内的数据
                start_idx = max(0, list(dates).index(end_date) - window)
                start_date = dates[start_idx] if start_idx < len(dates) else dates[0]
                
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
                return factor, None
            
            return factor, {
                'long_ic_mean': np.mean(rolling_ics),
                'long_ic_std': np.std(rolling_ics),
                'ic_ir': np.mean(rolling_ics) / (np.std(rolling_ics) + 1e-8),
                'recent_ic_mean': np.mean(rolling_ics[-3:]) if len(rolling_ics) >= 3 else np.mean(rolling_ics),
                'pos_rate': sum(1 for ic in rolling_ics if ic > 0) / len(rolling_ics),
                'n_steps': len(rolling_ics)
            }
        
        # 并行执行
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(compute_factor_ic, f): f for f in factor_list}
            
            for future in as_completed(futures):
                factor, result = future.result()
                if result is not None:
                    results[factor] = result
        
        logger.info(f"完成稳定性IC计算: {len(results)}/{len(factor_list)} 个因子有效")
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
        
        # 按long_ic排序
        candidates.sort(key=lambda x: x[1]['long_ic_mean'], reverse=True)
        selected = [f for f, _ in candidates]
        
        # 至少保留min_factors个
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
        
        return layers


class IC_CACHE:
    """IC缓存管理器"""
    
    def __init__(self, cache_dir: str = "storage/models/output/ic_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def get_cache_path(self, year: int) -> Path:
        return self.cache_dir / f"ic_cache_{year}.pkl"
    
    def load(self, year: int) -> Optional[Dict]:
        """加载缓存"""
        cache_path = self.get_cache_path(year)
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}")
        return None
    
    def save(self, year: int, data: Dict):
        """保存缓存"""
        cache_path = self.get_cache_path(year)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"IC缓存已保存: {cache_path}")
        except Exception as e:
            logger.error(f"保存缓存失败: {e}")


class AlphaEngineeringPipelineV5:
    """Alpha工程完整流水线 v5 - 高性能版本"""

    def __init__(self, config: Dict = None):
        self.ae = AlphaEngineeringV5(config)
        self.cache = IC_CACHE()
        self.config = config or {}

    def run_pipeline(
        self,
        df: pl.DataFrame,
        original_factors: List[str],
        year: int,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        完整Alpha工程流水线 v5
        
        优化：
        1. 快速并行计算IC
        2. 缓存机制
        3. 采样计算
        """
        logger.info("="*80)
        logger.info(f"Alpha Engineering Pipeline v5 (High Performance) - {year}")
        logger.info("="*80)
        
        result = {
            'original_factors': original_factors,
            'n_original': len(original_factors),
            'year': year
        }
        
        # 计算future_return
        if 'future_return' not in df.columns:
            df = df.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
            ])
        
        # Step 1: 快速稳定性IC计算
        logger.info("\n[Step 1/3] 快速计算稳定性IC...")
        
        # 尝试从缓存加载
        if use_cache:
            cached = self.cache.load(year)
            if cached is not None:
                logger.info("  从缓存加载IC数据")
                stability_results = cached
            else:
                stability_results = self.ae.calculate_stability_ic_fast(df, original_factors)
                self.cache.save(year, stability_results)
        else:
            stability_results = self.ae.calculate_stability_ic_fast(df, original_factors)
        
        result['stability_results'] = stability_results
        
        # Step 2: 稳定性筛选
        logger.info("\n[Step 2/3] 稳定性筛选...")
        selected_factors = self.ae.select_by_stability(stability_results)
        
        if not selected_factors:
            logger.warning("稳定性筛选后无因子，使用原始因子")
            selected_factors = original_factors
        
        result['selected_factors'] = selected_factors
        result['n_selected'] = len(selected_factors)
        
        # Step 3: 因子分层
        logger.info("\n[Step 3/3] 因子分层...")
        layers = self.ae.layer_factors(selected_factors)
        result['layers'] = layers
        
        # 打印结果
        self._print_summary(result)
        
        return result

    def _print_summary(self, result: Dict):
        """打印结果汇总"""
        print("\n" + "="*80)
        print(f"Alpha Engineering v5 结果汇总 - {result['year']}")
        print("="*80)
        
        print(f"\n📊 因子数量:")
        print(f"  原始: {result['n_original']} → 筛选后: {result['n_selected']}")
        
        if 'layers' in result:
            print(f"\n📦 因子分层:")
            for layer, factors in result['layers'].items():
                if factors:
                    print(f"  {layer}: {factors}")
        
        print("="*80 + "\n")
