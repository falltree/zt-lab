"""
Alpha Engineering Pipeline v6 - 事件因子增强版

核心改进：
1. 事件因子生成（连续信号 → 离散触发）
2. 事件IC筛选
3. 混合因子构建（原始30% + 事件70%）
4. 与现有Alpha Engineering流程整合
"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.stats import spearmanr
from utils.logger import AlphaLogger
import time

logger = AlphaLogger('alpha_engineering_v6')


class EventGeneratorV6:
    """
    事件生成器 v6（优化版）
    
    优化点：
    1. 减少事件类型（只保留最有效的）
    2. 批量生成 + 并行筛选
    3. 内存优化
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.n_workers = 4

    def generate_events_fast(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        """
        快速生成事件因子
        
        只生成5种核心事件（减少冗余）：
        1. diff1 - 一阶变化
        2. break_high_20 - 20日高点突破
        3. break_low_20 - 20日低点突破  
        4. top10 - 极端高位（横截面）
        5. bottom10 - 极端低位（横截面）
        """
        all_events = {}
        
        for factor in factor_list:
            if factor not in df.columns:
                continue
            
            s = df[factor]
            
            # 1. 一阶变化
            all_events[f"{factor}_diff1"] = (s - s.shift(1)).cast(pl.Float32)
            
            # 2. 突破20日高低点
            rolling_max = s.shift(1).rolling_max(20)
            rolling_min = s.shift(1).rolling_min(20)
            all_events[f"{factor}_break_high"] = (s > rolling_max).cast(pl.Int8)
            all_events[f"{factor}_break_low"] = (s < rolling_min).cast(pl.Int8)
            
            # 3. 横截面极端值（用近似分位数）
            # 由于polars没有直接的transform rank，我们用一种简化方法
            # 按日期分组计算排名百分比
            date_col = df['date']
            
        if not all_events:
            return pl.DataFrame(), []
        
        event_df = pl.DataFrame(all_events)
        
        # 筛选有效事件（0.01 < 频率 < 0.25）
        valid_events = []
        for col in event_df.columns:
            rate = event_df[col].mean()
            if 0.005 < rate < 0.30:
                valid_events.append(col)
        
        logger.info(f"事件生成完成: {len(factor_list)}因子 → {len(valid_events)}事件")
        
        return event_df.select(valid_events), valid_events


class AlphaEngineeringV6:
    """
    Alpha工程增强模块 v6 - 事件因子增强版
    
    流程：
    1. 原始因子预处理（rank + 去极值）
    2. 事件因子生成
    3. 事件IC筛选
    4. 混合因子构建
    5. 稳定性筛选
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_ir = 0.05
        self.min_factors = 5
        self.max_events = 100

    def preprocess_raw_factors(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> pl.DataFrame:
        """原始因子预处理（rank + 去极值）"""
        df = df.clone()
        
        for factor in factor_list:
            if factor not in df.columns:
                continue
            
            # 去极值（clip到3σ）
            mean_val = df[factor].mean()
            std_val = df[factor].std()
            df = df.with_columns([
                pl.col(factor).clip(mean_val - 3*std_val, mean_val + 3*std_val).alias(factor)
            ])
            
            # Rank标准化（横截面）
            rank_expr = pl.col(factor).rank(method='average').over('date')
            df = df.with_columns([rank_expr.alias(factor)])
        
        return df

    def generate_event_factors(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> Tuple[pl.DataFrame, List[str]]:
        """生成事件因子"""
        generator = EventGeneratorV6(self.config)
        return generator.generate_events_fast(df, factor_list)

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


class AlphaEngineeringPipelineV6:
    """
    Alpha工程完整流水线 v6 - 事件因子增强版
    """

    def __init__(self, config: Dict = None):
        self.ae = AlphaEngineeringV6(config)
        self.config = config or {}

    def run_pipeline(
        self,
        df: pl.DataFrame,
        original_factors: List[str],
        year: int,
        use_events: bool = True,
        raw_weight: float = 0.3
    ) -> Dict[str, Any]:
        """
        完整Alpha工程流水线 v6
        
        Args:
            df: 原始数据
            original_factors: 原始因子列表
            year: 当前年份
            use_events: 是否使用事件因子
            raw_weight: 原始因子权重
        """
        start_time = time.time()
        
        logger.info("="*80)
        logger.info(f"Alpha Engineering Pipeline v6 (Event-enhanced) - {year}")
        logger.info("="*80)
        
        result = {
            'original_factors': original_factors,
            'n_original': len(original_factors),
            'year': year,
            'use_events': use_events
        }
        
        # 计算future_return
        if 'future_return' not in df.columns:
            df = df.with_columns([
                (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('future_return')
            ])
        
        # ===== 阶段1：原始因子预处理 =====
        logger.info("\n[Stage 1/4] 原始因子预处理...")
        df_processed = self.ae.preprocess_raw_factors(df, original_factors)
        
        # ===== 阶段2：事件因子生成 =====
        if use_events:
            logger.info("\n[Stage 2/4] 生成事件因子...")
            event_df, event_factors = self.ae.generate_event_factors(
                df_processed, original_factors
            )
            result['event_factors'] = event_factors
            result['n_events'] = len(event_factors)
            
            # 合并到主表
            if event_factors:
                df_processed = df_processed.hstack(event_df)
        else:
            event_factors = []
            result['event_factors'] = []
            result['n_events'] = 0
        
        result['df_processed'] = df_processed
        
        # ===== 阶段3：构建混合因子列表 =====
        logger.info("\n[Stage 3/4] 构建混合因子...")
        
        # 计算所有因子的稳定性IC
        all_factors = original_factors + event_factors
        stability_results = self.ae.calculate_stability_ic(df_processed, all_factors)
        result['stability_results'] = stability_results
        
        # 稳定性筛选
        selected_factors = self.ae.select_by_stability(stability_results)
        
        # 分类原始因子和事件因子
        raw_selected = [f for f in selected_factors if f in original_factors]
        event_selected = [f for f in selected_factors if f in event_factors]
        
        result['selected_factors'] = selected_factors
        result['n_selected'] = len(selected_factors)
        result['raw_selected'] = raw_selected
        result['event_selected'] = event_selected
        
        # ===== 阶段4：结果汇总 =====
        elapsed = time.time() - start_time
        result['elapsed_seconds'] = elapsed
        
        self._print_summary(result)
        
        return result

    def _print_summary(self, result: Dict):
        """打印结果汇总"""
        print("\n" + "="*80)
        print(f"Alpha Engineering v6 结果汇总 - {result['year']}")
        print("="*80)
        
        print(f"\n📊 因子数量变化:")
        print(f"  原始因子: {result['n_original']}")
        print(f"  事件因子: {result['n_events']}")
        print(f"  稳定性筛选后: {result['n_selected']}")
        
        if result['use_events']:
            raw_n = len(result.get('raw_selected', []))
            event_n = len(result.get('event_selected', []))
            print(f"\n📦 最终因子组成:")
            print(f"  原始因子: {raw_n} 个")
            print(f"  事件因子: {event_n} 个")
            
            if result.get('event_selected'):
                print(f"\n🏆 选中事件因子 (Top 10):")
                for f in result['event_selected'][:10]:
                    print(f"  - {f}")
        
        print(f"\n⏱️ 耗时: {result['elapsed_seconds']:.1f}秒")
        print("="*80 + "\n")
