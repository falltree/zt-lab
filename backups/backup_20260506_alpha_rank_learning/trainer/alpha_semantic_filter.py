import polars as pl
from typing import Dict
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_semantic_filter')


class AlphaSemanticFilter:
    """
    Alpha语义过滤器 - 基于语义规则过滤Alpha

    核心功能：
    - 强制语义过滤（防止垃圾Alpha）
    - 按模板类型筛选
    - 严格质量控制
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_ic_mean = self.config.get('min_ic_mean', 0.01)
        self.min_pos_rate = self.config.get('min_pos_rate', 0.55)
        self.min_ic_ir = self.config.get('min_ic_ir', 0.2)

    def filter(self, ic_df: pl.DataFrame) -> pl.DataFrame:
        """
        语义过滤 - 强制质量标准

        Args:
            ic_df: IC统计DataFrame

        Returns:
            过滤后的Alpha
        """
        if ic_df.is_empty():
            return ic_df

        logger.info(f"Semantic filtering {ic_df.height} alphas...")

        filtered = ic_df.filter(
            (pl.col("ic_mean") > self.min_ic_mean) &
            (pl.col("pos_rate") > self.min_pos_rate) &
            (pl.col("ic_ir") > self.min_ic_ir)
        )

        logger.info(f"After semantic filter: {filtered.height} alphas passed")

        return filtered

    def filter_by_type(self, ic_df: pl.DataFrame, alpha_type: str) -> pl.DataFrame:
        """
        按Alpha类型过滤

        Args:
            ic_df: IC统计DataFrame
            alpha_type: Alpha类型（如 'trend', 'revert', 'break'）

        Returns:
            指定类型的Alpha
        """
        if ic_df.is_empty():
            return ic_df

        filtered = ic_df.filter(pl.col("alpha").str.contains(alpha_type))

        logger.info(f"Filtered {filtered.height} alphas by type: {alpha_type}")

        return filtered

    def filter_top_by_type(self, ic_df: pl.DataFrame, top_k: int = 5) -> pl.DataFrame:
        """
        每种类型选Top K

        Args:
            ic_df: IC统计DataFrame
            top_k: 每种类型选多少个

        Returns:
            按类型精选的Alpha
        """
        if ic_df.is_empty():
            return ic_df

        results = []

        types = ['trend', 'revert', 'break', 'mom']

        for alpha_type in types:
            type_df = self.filter_by_type(ic_df, alpha_type)
            if type_df.height > 0:
                results.append(type_df.sort("ic_ir", descending=True).head(top_k))

        if not results:
            return pl.DataFrame()

        combined = pl.concat(results)

        logger.info(f"Selected {combined.height} alphas (top {top_k} per type)")

        return combined

    def get_filter_summary(self, ic_df: pl.DataFrame) -> str:
        """生成过滤摘要"""
        if ic_df.is_empty():
            return "No alpha to summarize"

        total = ic_df.height
        passed = ic_df.filter(
            (pl.col("ic_mean") > self.min_ic_mean) &
            (pl.col("pos_rate") > self.min_pos_rate) &
            (pl.col("ic_ir") > self.min_ic_ir)
        ).height

        lines = []
        lines.append("=" * 60)
        lines.append("Alpha Semantic Filter Summary")
        lines.append("=" * 60)

        lines.append(f"\n📊 过滤标准：")
        lines.append(f"  - IC均值 > {self.min_ic_mean}")
        lines.append(f"  - 正率 > {self.min_pos_rate}")
        lines.append(f"  - IC_IR > {self.min_ic_ir}")

        lines.append(f"\n📈 过滤结果：")
        lines.append(f"  - 总数: {total}")
        lines.append(f"  - 通过: {passed} ({passed/total:.1%})")

        return "\n".join(lines)
