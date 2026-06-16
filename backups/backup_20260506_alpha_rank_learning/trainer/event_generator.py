"""
事件因子生成器 v1

核心功能：
1. 将连续信号 → 离散触发事件
2. 五种事件类型：cross、breakout、reversal、acceleration、extreme
3. 批量生成 + IC筛选
4. 内存优化（稀疏化 + 删除低频事件）
"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple, Optional
from scipy.stats import spearmanr
from utils.logger import AlphaLogger

logger = AlphaLogger('event_generator')


class EventGenerator:
    """
    事件因子生成器
    
    三类信号：
    1. Level - 原始数值
    2. Change - 一阶/二阶变化
    3. Event - 触发事件（核心）
    
    五种事件类型：
    - cross: 零轴穿越
    - breakout: 突破（N日高/低点）
    - reversal: 反转（从极端位置回归）
    - acceleration: 加速（变化率增加）
    - extreme: 极端值（超买/超卖）
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        
    def generate_all(self, df: pl.DataFrame, factor_name: str) -> pl.DataFrame:
        """
        为单个因子生成所有事件
        
        Args:
            df: 数据（包含factor_name列）
            factor_name: 因子名称
        
        Returns:
            包含所有事件列的DataFrame
        """
        if factor_name not in df.columns:
            return pl.DataFrame()
        
        out = {}
        s = df[factor_name]
        
        # ===== 1. Change（一阶/二阶变化）=====
        out[f"{factor_name}_diff1"] = s - s.shift(1)
        out[f"{factor_name}_diff2"] = out[f"{factor_name}_diff1"] - out[f"{factor_name}_diff1"].shift(1)
        
        # ===== 2. Cross（零轴穿越）=====
        prev = s.shift(1)
        out[f"{factor_name}_cross_up"] = ((s > 0) & (prev <= 0)).cast(pl.Int8)
        out[f"{factor_name}_cross_down"] = ((s < 0) & (prev >= 0)).cast(pl.Int8)
        
        # ===== 3. Breakout（突破N日高/低点）=====
        for win in [5, 10, 20]:
            rolling_max = s.shift(1).rolling_max(win)
            rolling_min = s.shift(1).rolling_min(win)
            out[f"{factor_name}_break_high_{win}"] = (s > rolling_max).cast(pl.Int8)
            out[f"{factor_name}_break_low_{win}"] = (s < rolling_min).cast(pl.Int8)
        
        # ===== 4. Acceleration（加速/减速）=====
        diff1 = out[f"{factor_name}_diff1"]
        diff2 = out[f"{factor_name}_diff2"]
        out[f"{factor_name}_acc_up"] = ((diff1 > 0) & (diff2 > 0)).cast(pl.Int8)
        out[f"{factor_name}_acc_down"] = ((diff1 < 0) & (diff2 < 0)).cast(pl.Int8)
        
        # ===== 5. Extreme（极端值 - 分位数）=====
        # 使用横截面分位数
        rank_expr = s.rank(method='average').cast(pl.Float64) / s.count().cast(pl.Float64)
        out[f"{factor_name}_top10"] = (rank_expr > 0.9).cast(pl.Int8)
        out[f"{factor_name}_bottom10"] = (rank_expr < 0.1).cast(pl.Int8)
        
        return pl.DataFrame(out)


class EventFilter:
    """
    事件筛选器
    
    关键优化：
    1. 删除低频事件（保留 0.01 < event_rate < 0.3）
    2. IC筛选（保留IC显著的）
    3. 稀疏化存储（Int8）
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_event_rate = 0.01
        self.max_event_rate = 0.30
        self.min_ic = 0.005

    def filter_by_frequency(self, event_df: pl.DataFrame) -> List[str]:
        """删除低频/高频事件"""
        selected = []
        
        for col in event_df.columns:
            event_rate = event_df[col].mean()
            if self.min_event_rate <= event_rate <= self.max_event_rate:
                selected.append(col)
        
        logger.info(f"频率筛选: {len(event_df.columns)} → {len(selected)}")
        return selected

    def filter_by_ic(
        self,
        event_df: pl.DataFrame,
        future_return: pl.Series,
        top_n: int = 50
    ) -> List[str]:
        """按IC筛选事件"""
        ic_scores = {}
        
        for col in event_df.columns:
            valid = event_df.select([col]).drop_nulls()
            if len(valid) < 100:
                continue
            
            event_vals = valid[col].to_numpy()
            future_vals = future_return.to_numpy()[:len(event_vals)]
            
            valid_mask = np.isfinite(event_vals) & np.isfinite(future_vals)
            if valid_mask.sum() < 50:
                continue
            
            ic, _ = spearmanr(event_vals[valid_mask], future_vals[valid_mask])
            if not np.isnan(ic) and abs(ic) > self.min_ic:
                ic_scores[col] = ic
        
        # 按IC绝对值排序，保留Top N
        sorted_events = sorted(ic_scores.items(), key=lambda x: abs(x[1]), reverse=True)
        selected = [e[0] for e in sorted_events[:top_n]]
        
        logger.info(f"IC筛选: {len(ic_scores)} → {len(selected)} (Top {top_n})")
        
        return selected, ic_scores


class EventEngineering:
    """
    事件工程完整流程
    
    1. 批量生成事件因子
    2. 频率筛选
    3. IC筛选
    4. 与原始因子整合
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.generator = EventGenerator(config)
        self.filter = EventFilter(config)

    def build_event_factors(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        future_return_col: str = 'future_return',
        max_events_per_factor: int = 50
    ) -> Tuple[pl.DataFrame, List[str]]:
        """
        批量生成事件因子
        
        Args:
            df: 原始数据
            factor_list: 因子列表
            future_return_col: 未来收益列名
            max_events_per_factor: 每个因子最多保留的事件数
        
        Returns:
            event_df: 事件因子DataFrame
            selected_events: 被选中的事件列表
        """
        logger.info(f"开始生成事件因子: {len(factor_list)} 个因子")
        
        all_events = {}
        
        for i, factor in enumerate(factor_list):
            if factor not in df.columns:
                continue
            
            # 生成该因子的所有事件
            event_df = self.generator.generate_all(df, factor)
            
            # 添加到总表
            for col in event_df.columns:
                all_events[col] = event_df[col]
            
            if (i + 1) % 10 == 0:
                logger.info(f"  已处理 {i+1}/{len(factor_list)} 个因子")
        
        if not all_events:
            logger.warning("没有生成任何事件因子！")
            return pl.DataFrame(), []
        
        # 合并所有事件
        event_df = pl.DataFrame(all_events)
        logger.info(f"生成事件总数: {len(event_df.columns)}")
        
        # 频率筛选
        freq_selected = self.filter.filter_by_frequency(event_df)
        
        if not freq_selected:
            logger.warning("频率筛选后无事件！")
            return pl.DataFrame(), []
        
        # 进一步筛选
        event_df_filtered = event_df.select(freq_selected)
        
        # IC筛选
        future_return = df[future_return_col]
        ic_selected, ic_scores = self.filter.filter_by_ic(
            event_df_filtered, 
            future_return,
            top_n=max_events_per_factor
        )
        
        if not ic_selected:
            logger.warning("IC筛选后无事件！")
            return pl.DataFrame(), []
        
        # 返回最终事件
        final_event_df = event_df.select(ic_selected)
        
        logger.info(f"最终事件因子: {len(ic_selected)} 个")
        
        return final_event_df, ic_selected

    def build_hybrid_factors(
        self,
        df: pl.DataFrame,
        raw_factors: List[str],
        event_factors: List[str],
        raw_weight: float = 0.3
    ) -> pl.DataFrame:
        """
        构建混合因子（原始 + 事件）
        
        Args:
            df: 原始数据
            raw_factors: 原始因子列表
            event_factors: 事件因子列表
            raw_weight: 原始因子权重
        
        Returns:
            包含所有因子的DataFrame
        """
        selected_cols = []
        
        # 添加原始因子（选择最重要的）
        for f in raw_factors[:10]:  # 最多10个原始因子
            if f in df.columns:
                selected_cols.append(f)
        
        # 添加事件因子
        selected_cols.extend(event_factors)
        
        # 去重
        selected_cols = list(dict.fromkeys(selected_cols))
        
        # 返回选中的列
        result = df.select(selected_cols)
        
        logger.info(f"混合因子构建完成: {len(selected_cols)} 个")
        logger.info(f"  原始因子: {len([c for c in selected_cols if c in raw_factors])}")
        logger.info(f"  事件因子: {len([c for c in selected_cols if c in event_factors])}")
        
        return result


def batch_build_events(
    df: pl.DataFrame,
    factor_list: List[str],
    future_return_col: str = 'future_return'
) -> Tuple[pl.DataFrame, List[str]]:
    """
    批量构建事件因子的便捷函数
    """
    ee = EventEngineering()
    return ee.build_event_factors(df, factor_list, future_return_col)
