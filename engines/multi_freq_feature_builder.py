"""
多周期特征融合引擎 (MultiFreqFeatureBuilder) - Polars纯实现

核心功能：将60分钟横截面数据聚合到日线维度
60分钟数据不能直接参与训练，必须先通过本模块转换为日线特征

核心价值：提供"日内结构信息"增强日线Alpha

性能特点：
- ✅ 纯Polars实现（Rust引擎）
- ✅ 单次groupby完成所有聚合
- ✅ 自动多核并行
- ✅ 支持Lazy模式
- ✅ 按月流式处理

聚合统计量：
- mean: 均值
- std: 标准差
- max: 最大值
- min: 最小值
- last: 最后一个值
- trend: 趋势 (last - first)
- pos: 正值比例
"""

import polars as pl
from typing import Optional, Dict, Tuple, List
from utils.logger import AlphaLogger

logger = AlphaLogger('multi_freq_feature_builder')


class MultiFreqFeatureBuilder:
    """
    多周期特征融合器 - Polars纯实现

    输入:
        - daily_df: 日线横截面数据 (Polars DataFrame)
        - min60_df: 60分钟横截面数据 (Polars DataFrame)

    输出:
        - enhanced_daily_df: 增强后的日线数据，与原日线CS同维度
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.exclude_cols = {"date", "symbol", "symbol_index", "stock_code", 
                            "datetime", "time", "open", "high", "low", "close", 
                            "volume", "amount", "future_return", "__index_level_0__", "month"}
        # 移除冗余因子（只保留最有效40个）
        self.remove_factors = {"zl12", "zd", "jzd", "ma30", "mavol5", "mtmma"}

    def transform(self, daily_df: pl.DataFrame, min60_df: pl.DataFrame) -> pl.DataFrame:
        """
        主转换函数：将min60聚合到daily维度（纯Polars实现）

        Args:
            daily_df: 日线横截面数据 (Polars DataFrame)
            min60_df: 60分钟横截面数据 (Polars DataFrame)

        Returns:
            enhanced_daily_df: 增强后的日线数据 (Polars DataFrame)
        """
        logger.info("=" * 60)
        logger.info("MultiFreqFeatureBuilder: Polars Pure Implementation")
        logger.info("=" * 60)

        logger.info(f"Daily数据: {daily_df.shape}")
        logger.info(f"Min60数据: {min60_df.shape}")

        if "symbol_index" in daily_df.columns:
            daily_df = daily_df.with_columns(pl.col("symbol_index").cast(pl.UInt32))
            min60_df = min60_df.with_columns(pl.col("symbol_index").cast(pl.UInt32))

        factor_cols = [
            col for col in min60_df.columns 
            if col not in self.exclude_cols
            and col not in self.remove_factors
            and not col.endswith("_rank")
            and not col.endswith("_std")
        ]

        logger.info(f"待聚合因子列: {len(factor_cols)}")

        if len(factor_cols) == 0:
            logger.warning("没有可聚合的因子列")
            return daily_df

        intraday_agg = self._aggregate_min60_fast(min60_df, factor_cols)

        if "date" not in daily_df.columns:
            if "datetime" in daily_df.columns:
                daily_df = daily_df.with_columns(pl.col("datetime").cast(pl.Date).alias("date"))
            else:
                logger.error("daily_df缺少date或datetime列")
                return daily_df

        if "date" not in min60_df.columns:
            if "datetime" in min60_df.columns:
                min60_df = min60_df.with_columns(pl.col("datetime").cast(pl.Date).alias("date"))

        daily_df = daily_df.with_columns(pl.col("date").cast(pl.Date))
        intraday_agg = intraday_agg.with_columns(pl.col("date").cast(pl.Date))

        X = daily_df.join(intraday_agg, on=["date", "symbol_index"], how="left")

        logger.info(f"增强后日线数据: {X.shape}")
        logger.info(f"新增特征数: {len(X.columns) - len(daily_df.columns)}")

        return X

    def _aggregate_min60_fast(self, min60_df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        """
        超高效聚合：单次groupby完成所有计算（精简版：只保留3种最有信息的特征）

        关键优化：
        - 只保留 trend（趋势）、std（波动）、pos（方向稳定性）
        - 删除 mean/max/min/last（信息冗余严重）
        - 特征从 48×7=336列 → 48×3=144列

        Args:
            min60_df: 60分钟数据
            factor_cols: 要聚合的因子列列表

        Returns:
            aggregated_df: 聚合后的特征
        """
        exprs = []

        for col in factor_cols:
            exprs += [
                (pl.col(col).last() - pl.col(col).first()).alias(f"{col}_trend"),
                pl.col(col).std().alias(f"{col}_std"),
                (pl.col(col) > 0).mean().alias(f"{col}_pos"),
            ]

        result = min60_df.group_by(["date", "symbol_index"]).agg(exprs)

        logger.info(f"聚合完成! 生成 {len(result.columns)} 个特征（精简版）")

        return result

    def transform_lazy(self, daily_lf: pl.LazyFrame, min60_lf: pl.LazyFrame) -> pl.LazyFrame:
        """
        Lazy模式转换（推荐用于大数据量）

        Args:
            daily_lf: 日线数据 (LazyFrame)
            min60_lf: 60分钟数据 (LazyFrame)

        Returns:
            enhanced_lf: 增强后的日线数据 (LazyFrame)
        """
        factor_cols = [
            col for col in min60_lf.collect_schema().names()
            if col not in self.exclude_cols
        ]

        exprs = []
        for col in factor_cols:
            exprs += [
                pl.col(col).mean().alias(f"{col}_mean"),
                pl.col(col).std().alias(f"{col}_std"),
                pl.col(col).max().alias(f"{col}_max"),
                pl.col(col).min().alias(f"{col}_min"),
                pl.col(col).last().alias(f"{col}_last"),
                (pl.col(col).last() - pl.col(col).first()).alias(f"{col}_trend"),
                (pl.col(col) > 0).mean().alias(f"{col}_pos"),
            ]

        intraday_lf = min60_lf.group_by(["date", "symbol_index"]).agg(exprs)

        result_lf = daily_lf.join(intraday_lf, on=["date", "symbol_index"], how="left")

        return result_lf

    def transform_by_month(
        self,
        daily_df: pl.DataFrame,
        min60_df: pl.DataFrame,
        month_filter: Optional[str] = None
    ) -> pl.DataFrame:
        """
        按月分块转换（控制内存）

        Args:
            daily_df: 日线数据
            min60_df: 60分钟数据
            month_filter: 月份过滤（如 "2025-01"）

        Returns:
            增强后的日线数据
        """
        if month_filter:
            year, month = month_filter.split("-")
            daily_df = daily_df.filter(
                (pl.col("date").dt.year() == int(year)) & 
                (pl.col("date").dt.month() == int(month))
            )
            min60_df = min60_df.filter(
                (pl.col("date").dt.year() == int(year)) & 
                (pl.col("date").dt.month() == int(month))
            )

        return self.transform(daily_df, min60_df)


def transform_fast(min60_df: pl.DataFrame) -> pl.DataFrame:
    """
    快速聚合函数（单文件调用）

    Args:
        min60_df: 60分钟数据 (Polars DataFrame)

    Returns:
        aggregated_df: 聚合后的日线级特征
    """
    exclude_cols = {"date", "symbol", "symbol_index", "stock_code", 
                    "datetime", "time", "open", "high", "low", "close", 
                    "volume", "amount", "future_return"}

    factor_cols = [
        col for col in min60_df.columns 
        if col not in exclude_cols
    ]

    exprs = []
    for col in factor_cols:
        exprs += [
            pl.col(col).mean().alias(f"{col}_mean"),
            pl.col(col).std().alias(f"{col}_std"),
            pl.col(col).max().alias(f"{col}_max"),
            pl.col(col).min().alias(f"{col}_min"),
            pl.col(col).last().alias(f"{col}_last"),
            (pl.col(col).last() - pl.col(col).first()).alias(f"{col}_trend"),
            (pl.col(col) > 0).mean().alias(f"{col}_pos"),
        ]

    return min60_df.group_by(["date", "symbol_index"]).agg(exprs)
