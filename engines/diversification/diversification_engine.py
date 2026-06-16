"""
Dynamic Diversification Engine - 动态分散化引擎
根据regime/entropy/crowding动态决定组合应该集中还是分散
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("diversification_engine", "trainhub")

from engines.exposure.exposure_engine import ExposureEngine, FACTOR_SUBSTYLE_MAP, SUBSTYLE_NAMES
from engines.entropy.entropy_engine import EntropyEngine


class DiversificationEngine:
    """动态分散化引擎 - Regime-aware组合分散化"""

    # 每种regime下的风格权重约束
    REGIME_CONSTRAINTS = {
        "strong_trend": {"max_single_style": 0.55, "min_styles": 2, "target_entropy": 0.45},
        "momentum": {"max_single_style": 0.50, "min_styles": 2, "target_entropy": 0.50},
        "weak_trend": {"max_single_style": 0.45, "min_styles": 3, "target_entropy": 0.55},
        "squeeze": {"max_single_style": 0.38, "min_styles": 3, "target_entropy": 0.60},
        "reversal": {"max_single_style": 0.42, "min_styles": 3, "target_entropy": 0.55},
        "panic": {"max_single_style": 0.35, "min_styles": 4, "target_entropy": 0.65},
    }

    @classmethod
    def diversify_topn(cls, topn_df: pl.DataFrame, cs_df: pl.DataFrame,
                       regime: str = "squeeze", n: int = 20) -> Tuple[pl.DataFrame, Dict]:
        """
        对TopN进行动态分散化

        核心思想：不是硬编码规则，而是根据regime动态调整

        Args:
            topn_df: 原始TopN（按score排序），需包含 symbol, score, name 列
            cs_df: 全市场CS数据
            regime: 当前市场状态
            n: 目标选股数

        Returns:
            (分散化后的TopN, 分散化报告)
        """
        if topn_df.is_empty():
            return topn_df, {"method": "none", "reason": "empty input"}

        constraints = cls.REGIME_CONSTRAINTS.get(regime, cls.REGIME_CONSTRAINTS["squeeze"])

        # Step 1: 计算当前暴露
        style_exposure = ExposureEngine.compute_substyle_exposure(topn_df, cs_df)
        entropy_result = EntropyEngine.compute_style_entropy(style_exposure)

        # Step 2: 判断是否需要分散化
        needs_diversify = (
            entropy_result["normalized_entropy"] < constraints["target_entropy"]
            or entropy_result["max_style_pct"] > constraints["max_single_style"]
        )

        if not needs_diversify:
            report = {
                "method": "none",
                "reason": "already_diversified",
                "style_exposure": style_exposure,
                "entropy": entropy_result,
                "regime": regime,
            }
            return topn_df.head(n), report

        # Step 3: 执行分散化 - 风格感知重采样
        diversified, diversify_report = cls._style_aware_resample(
            topn_df, cs_df, regime, n, constraints
        )

        # Step 4: 验证分散化效果
        new_exposure = ExposureEngine.compute_substyle_exposure(diversified, cs_df)
        new_entropy = EntropyEngine.compute_style_entropy(new_exposure)

        report = {
            "method": "style_aware_resample",
            "regime": regime,
            "before": {
                "style_exposure": style_exposure,
                "entropy": entropy_result,
            },
            "after": {
                "style_exposure": new_exposure,
                "entropy": new_entropy,
            },
            "constraints": constraints,
            "improvement": new_entropy["normalized_entropy"] - entropy_result["normalized_entropy"],
        }

        return diversified, report

    @classmethod
    def _style_aware_resample(cls, topn_df: pl.DataFrame, cs_df: pl.DataFrame,
                               regime: str, n: int,
                               constraints: Dict) -> Tuple[pl.DataFrame, Dict]:
        """
        风格感知重采样

        策略：
        1. 将候选池按子风格分组
        2. 每个风格组分配配额（基于regime约束）
        3. 组内按score排序选取
        4. 不足的风格从候选池补充
        """
        # 扩大候选池（原始TopN的3倍）
        pool_size = min(n * 3, topn_df.height)
        pool = topn_df.head(pool_size)

        if pool.height <= n:
            return pool, {"method": "pool_too_small"}

        # 为每只股票标注子风格
        pool = cls._label_substyle(pool, cs_df)

        # 计算每个风格的配额
        style_counts = pool.group_by("eco_substyle").agg(pl.count().alias("count"))
        style_count_map = dict(zip(style_counts["eco_substyle"].to_list(),
                                    style_counts["count"].to_list()))
        active_styles = [s for s, c in style_count_map.items() if c > 0]

        if len(active_styles) <= 1:
            return pool.head(n), {"method": "single_style_only"}

        # 分配配额：均匀分配 + score加权微调
        min_styles = constraints["min_styles"]
        base_quota = max(1, n // min_styles)
        quotas = {}
        remaining = n

        # 先给每个活跃风格分配基础配额
        for style in active_styles[:min_styles]:
            alloc = min(base_quota, style_count_map.get(style, 0))
            quotas[style] = alloc
            remaining -= alloc

        # 剩余配额按score总和分配
        if remaining > 0:
            style_scores = pool.group_by("eco_substyle").agg(
                pl.col("score").sum().alias("total_score")
            )
            style_score_map = dict(zip(style_scores["eco_substyle"].to_list(),
                                        style_scores["total_score"].to_list()))

            total_score = sum(style_score_map.get(s, 0) for s in active_styles)
            if total_score > 0:
                for style in active_styles:
                    extra = int(remaining * style_score_map.get(style, 0) / total_score)
                    available = style_count_map.get(style, 0) - quotas.get(style, 0)
                    quotas[style] = quotas.get(style, 0) + min(extra, available)

        # 确保总数正确
        total_alloc = sum(quotas.values())
        if total_alloc < n:
            # 补充最高分的未选股票
            selected_symbols = set()
            for style, quota in quotas.items():
                style_pool = pool.filter(pl.col("eco_substyle") == style).sort("score", descending=True)
                for sym in style_pool["symbol"].head(quota).to_list():
                    selected_symbols.add(sym)

            remaining_slots = n - len(selected_symbols)
            if remaining_slots > 0:
                unselected = pool.filter(~pl.col("symbol").is_in(list(selected_symbols)))
                unselected = unselected.sort("score", descending=True)
                for sym in unselected["symbol"].head(remaining_slots).to_list():
                    selected_symbols.add(sym)

            result = pool.filter(pl.col("symbol").is_in(list(selected_symbols)))
            result = result.sort("score", descending=True)
            return result.head(n), {"method": "fill_remaining", "quotas": quotas}

        # 按配额选取
        selected_rows = []
        for style, quota in quotas.items():
            style_pool = pool.filter(pl.col("eco_substyle") == style).sort("score", descending=True)
            selected_rows.append(style_pool.head(quota))

        if selected_rows:
            result = pl.concat(selected_rows).sort("score", descending=True)
            return result.head(n), {"method": "quota_based", "quotas": quotas}

        return pool.head(n), {"method": "fallback"}

    @classmethod
    def _label_substyle(cls, df: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
        """
        为每只股票标注主导子风格

        基于因子z-score，取绝对值最大的因子所属风格
        """
        if df.is_empty():
            return df

        symbols = df["symbol"].to_list()
        cs_sub = cs_df.filter(pl.col("symbol").is_in(symbols))

        if cs_sub.is_empty():
            df = df.with_columns(pl.lit("unknown").alias("eco_substyle"))
            return df

        # 计算每个因子的z-score
        factor_cols = [f for f in FACTOR_SUBSTYLE_MAP.keys() if f in cs_sub.columns]

        if not factor_cols:
            df = df.with_columns(pl.lit("unknown").alias("eco_substyle"))
            return df

        # 找每只股票的主导风格（z-score绝对值最大的因子所属风格）
        style_labels = {}
        for row in cs_sub.iter_rows(named=True):
            sym = row["symbol"]
            max_z = 0
            dominant_style = "momentum"  # 默认

            for f in factor_cols:
                val = row.get(f)
                if val is None:
                    continue
                # 简单标准化：用全市场的mean/std
                col_mean = cs_sub[f].mean()
                col_std = cs_sub[f].std()
                if col_mean is not None and col_std and col_std > 1e-10:
                    z = abs((val - col_mean) / col_std)
                    if z > max_z:
                        max_z = z
                        dominant_style = FACTOR_SUBSTYLE_MAP.get(f, "momentum")

            style_labels[sym] = dominant_style

        # 添加标签列
        label_col = [style_labels.get(s, "unknown") for s in df["symbol"].to_list()]
        df = df.with_columns(pl.Series("eco_substyle", label_col))

        return df

    @classmethod
    def compute_ecology_features(cls, cs_df: pl.DataFrame,
                                  date_col: str = "date") -> pl.DataFrame:
        """
        计算Alpha Ecology特征（eco_前缀）

        这些特征将注入FeatureBuilder，作为新的特征组
        让LGBRanker自然学习多样性偏好

        Returns:
            添加了eco_特征列的DataFrame
        """
        if cs_df.is_empty():
            return cs_df

        # eco_style_dominance: 该股票主导风格的强度
        # eco_style_diversity: 该股票因子跨风格分布的均匀度
        # eco_reversal_signal: 该股票是否属于超跌反转风格
        # eco_trend_signal: 该股票是否属于趋势跟踪风格
        # eco_concentration_risk: 该股票所在风格的拥挤度

        factor_cols = [f for f in FACTOR_SUBSTYLE_MAP.keys() if f in cs_df.columns]
        if not factor_cols:
            return cs_df

        # 按风格分组计算z-score
        style_groups = {}
        for f in factor_cols:
            style = FACTOR_SUBSTYLE_MAP[f]
            if style not in style_groups:
                style_groups[style] = []
            style_groups[style].append(f)

        # 计算每个风格的平均z-score
        exprs = []
        for style, factors in style_groups.items():
            available = [f for f in factors if f in cs_df.columns]
            if available:
                # 风格强度 = 该风格所有因子z-score绝对值的均值
                z_exprs = [(pl.col(f) - pl.col(f).mean()) / (pl.col(f).std() + 1e-10)
                           for f in available]
                style_z = sum(z_exprs) / len(z_exprs)
                exprs.append(style_z.abs().alias(f"eco_{style}_strength"))

        if exprs:
            cs_df = cs_df.with_columns(exprs)

        # 后续特征：dominance, diversity, signals
        strength_cols = [f"eco_{s}_strength" for s in style_groups if f"eco_{s}_strength" in cs_df.columns]
        if strength_cols:
            # eco_style_dominance: 最强风格的强度
            # 用逐列比较替代pl.max避免列名冲突
            max_expr = pl.col(strength_cols[0])
            for c in strength_cols[1:]:
                max_expr = pl.when(pl.col(c) > max_expr).then(pl.col(c)).otherwise(max_expr)
            cs_df = cs_df.with_columns(max_expr.alias("eco_style_dominance"))

            # eco_style_diversity: 风格分布均匀度（1 - HHI）
            total_strength = sum(pl.col(c) for c in strength_cols) + 1e-10
            probs = [pl.col(c) / total_strength for c in strength_cols]
            hhi = sum(p * p for p in probs)
            cs_df = cs_df.with_columns(
                (1 - hhi).alias("eco_style_diversity")
            )

            # eco_reversal_signal: 反转风格是否主导
            if "eco_reversal_strength" in cs_df.columns:
                cs_df = cs_df.with_columns(
                    (pl.col("eco_reversal_strength") / (pl.col("eco_style_dominance") + 1e-10)).alias("eco_reversal_signal")
                )

            # eco_trend_signal: 趋势风格是否主导
            if "eco_trend_following_strength" in cs_df.columns:
                cs_df = cs_df.with_columns(
                    (pl.col("eco_trend_following_strength") / (pl.col("eco_style_dominance") + 1e-10)).alias("eco_trend_signal")
                )

        return cs_df
