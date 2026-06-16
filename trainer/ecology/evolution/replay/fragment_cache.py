"""Fragment Replay Cache - 预计算中间态加速Replay。

核心优化:
1. Rank Cache: 预计算每日每个因子的rank/zscore值
2. TopK Candidate Cache: 预计算每日Top100候选池
3. 按需构建，增量更新

预期效果: Replay从5s→1-2s
"""
from pathlib import Path

import polars as pl
from typing import Dict, List, Optional, Tuple

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("fragment_cache", "trainhub")


class FragmentCache:
    """Fragment Replay Cache管理器"""

    CACHE_DIR = "storage/evolution/cache"

    @classmethod
    def get_cache_path(cls) -> Path:
        return PathGuard.get_project_root() / cls.CACHE_DIR

    @classmethod
    def build_rank_cache(cls, cs_df: pl.DataFrame, rank_method: str = "zscore") -> pl.DataFrame:
        """预计算所有因子的rank/zscore值。

        对每个数值列，计算截面rank并缓存。
        返回包含原始列+rank列的DataFrame。
        """
        if cs_df.is_empty():
            return cs_df

        numeric_cols = [
            c for c in cs_df.columns
            if c not in ("date", "symbol", "year", "month", "regime_trend")
            and cs_df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)
        ]

        rank_exprs = []
        for col in numeric_cols:
            cleaned = pl.col(col).cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
            if rank_method == "zscore":
                ranked = (cleaned - cleaned.mean()) / (cleaned.std() + 1e-8)
            elif rank_method == "rank":
                ranked = cleaned.rank(method="average") / cleaned.count()
            elif rank_method == "robust_rank":
                iqr = cleaned.quantile(0.75) - cleaned.quantile(0.25)
                ranked = (cleaned - cleaned.median()) / (iqr + 1e-8)
            else:
                ranked = cleaned
            rank_exprs.append(ranked.alias(f"_rank_{col}"))

        result = cs_df.with_columns(rank_exprs)
        return result

    @classmethod
    def build_topk_candidates(cls, cs_df: pl.DataFrame,
                               factor_weights: Dict[str, float],
                               rank_method: str = "zscore",
                               topk: int = 100) -> Dict:
        """预计算每日TopK候选池。

        返回: {date: pl.DataFrame(topk stocks with alpha_score)}
        """
        if cs_df.is_empty():
            return {}

        dates = sorted(cs_df["date"].unique().to_list())
        candidates = {}

        for date in dates:
            day_cs = cs_df.filter(pl.col("date") == date)
            if day_cs.is_empty():
                continue

            score_parts = []
            for col_name, weight in factor_weights.items():
                rank_col = f"_rank_{col_name}"
                if rank_col in day_cs.columns:
                    score_parts.append(pl.col(rank_col) * weight)
                elif col_name in day_cs.columns:
                    cleaned = pl.col(col_name).cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
                    if rank_method == "zscore":
                        scored = (cleaned - cleaned.mean()) / (cleaned.std() + 1e-8)
                    elif rank_method == "rank":
                        scored = cleaned.rank(method="average") / cleaned.count()
                    else:
                        scored = cleaned
                    score_parts.append(scored * weight)

            if not score_parts:
                continue

            expr = score_parts[0]
            for part in score_parts[1:]:
                expr = expr + part

            day_cs = day_cs.with_columns(expr.alias("alpha_score"))
            day_cs = day_cs.with_columns(
                pl.col("alpha_score").rank(method="ordinal", descending=True).alias("rank")
            )
            top = day_cs.filter(pl.col("rank") <= topk)
            candidates[str(date)] = top.select(["symbol", "alpha_score", "rank"])

        return candidates

    @classmethod
    def build_cache_for_epoch(cls, cs_df: pl.DataFrame) -> Dict[str, pl.DataFrame]:
        """为整个epoch构建缓存。

        为每种rank_method预计算rank cache。
        返回: {rank_method: ranked_cs_df}
        """
        caches = {}
        for method in ["zscore", "rank", "robust_rank"]:
            logger.info(f"  Building rank cache for method={method}...")
            cached = cls.build_rank_cache(cs_df, method)
            caches[method] = cached
            logger.info(f"    Cached {cached.shape[0]} rows with {len([c for c in cached.columns if c.startswith('_rank_')])} rank columns")

        return caches
