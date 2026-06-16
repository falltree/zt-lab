import polars as pl
from typing import Dict, Optional
from utils.logger import AlphaLogger

logger = AlphaLogger('risk_manager')


class RiskManager:
    """
    风险控制模块（工业级）

    核心功能：
    - 标准化alpha（避免极端值）
    - 截断（防爆）
    - 可选：行业暴露控制（如果有行业数据）

    全Polars实现
    """

    def __init__(self, clip_min=-3, clip_max=3, min_std=1e-8):
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.min_std = min_std

    def apply(self, df: pl.DataFrame, combo_col: str = "alpha_combo") -> pl.DataFrame:
        """
        应用风险控制

        Args:
            df: 原始数据
            combo_col: 组合Alpha列名

        Returns:
            带alpha_norm和alpha_final的DataFrame
        """
        logger.info("Applying risk control...")

        # 检查列是否存在
        if combo_col not in df.columns:
            logger.warning(f"Column {combo_col} not found, skipping risk control")
            return df

        # === 1. 标准化alpha（按日期截面标准化）===
        df = df.with_columns([
            (
                (pl.col(combo_col) - pl.mean(combo_col).over("date"))
                / (pl.std(combo_col).over("date") + self.min_std)
            ).alias("alpha_norm")
        ])

        # === 2. 截断（防爆）===
        df = df.with_columns([
            pl.col("alpha_norm")
              .clip(self.clip_min, self.clip_max)
              .alias("alpha_final")
        ])

        logger.info(f"Risk control applied: clip [{self.clip_min}, {self.clip_max}]")

        return df

    def apply_with_stats(self, df: pl.DataFrame, combo_col: str = "alpha_combo") -> pl.DataFrame:
        """
        应用风险控制 + 统计信息

        Args:
            df: 原始数据
            combo_col: 组合Alpha列名

        Returns:
            带alpha_norm、alpha_final和统计信息的DataFrame
        """
        df = self.apply(df, combo_col)

        # 计算统计信息
        stats = df.group_by("date").agg([
            pl.col("alpha_final").mean().alias("alpha_mean"),
            pl.col("alpha_final").std().alias("alpha_std"),
            pl.col("alpha_final").min().alias("alpha_min"),
            pl.col("alpha_final").max().alias("alpha_max"),
            (pl.col("alpha_final") > 0).mean().alias("alpha_pos_rate"),
        ])

        logger.info(f"\n{self.get_stats_report(stats)}")

        return df, stats

    def get_stats_report(self, stats: pl.DataFrame) -> str:
        """生成统计报告"""
        lines = []
        lines.append("=" * 80)
        lines.append("Alpha Final Statistics Report")
        lines.append("=" * 80)

        overall_stats = stats.select([
            pl.col("alpha_mean").mean().alias("avg_mean"),
            pl.col("alpha_std").mean().alias("avg_std"),
            pl.col("alpha_min").min().alias("global_min"),
            pl.col("alpha_max").max().alias("global_max"),
            pl.col("alpha_pos_rate").mean().alias("avg_pos_rate"),
        ])

        for row in overall_stats.iter_rows(named=True):
            lines.append(f"\n📊 总体统计：")
            lines.append(f"  - 平均均值: {row['avg_mean']:>8.4f}")
            lines.append(f"  - 平均标准差: {row['avg_std']:>8.4f}")
            lines.append(f"  - 全局最小值: {row['global_min']:>8.4f}")
            lines.append(f"  - 全局最大值: {row['global_max']:>8.4f}")
            lines.append(f"  - 平均正率: {row['avg_pos_rate']:>8.1%}")

        return "\n".join(lines)
