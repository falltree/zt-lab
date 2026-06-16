import polars as pl
from typing import List, Dict
from utils.logger import AlphaLogger

logger = AlphaLogger('ic_by_regime')


class ICByRegime:
    """
    分Regime的IC计算引擎

    核心功能：
    - 按Regime分组计算Alpha的IC
    - 每个Regime独立评估Alpha表现
    """

    def __init__(self):
        pass

    def compute(self, df: pl.DataFrame, regime_df: pl.DataFrame) -> pl.DataFrame:
        """
        分Regime计算IC

        Args:
            df: 包含Alpha和label的数据
            regime_df: 包含date和regime的DataFrame

        Returns:
            分Regime的IC统计结果
        """
        logger.info("Computing IC by regime...")

        # === 合并regime信息 ===
        df = df.join(regime_df, on="date")

        # === 获取Alpha列 ===
        alpha_cols = [c for c in df.columns if c.startswith("a_")]

        if not alpha_cols:
            logger.warning("No Alpha columns found")
            return pl.DataFrame()

        results = []

        for col in alpha_cols:
            # === 按Regime和date分组计算IC ===
            ic = (
                df.group_by(["regime", "date"])
                .agg(pl.corr(col, "label").alias("ic"))
                .filter(pl.col("ic").is_not_nan())
            )

            # === 按Regime聚合统计 ===
            stat = ic.group_by("regime").agg([
                pl.mean("ic").alias("ic_mean"),
                pl.std("ic").alias("ic_std"),
                (pl.col("ic") > 0).mean().alias("pos_rate"),
                pl.count("ic").alias("n_dates")
            ])

            stat = stat.with_columns([
                pl.lit(col).alias("alpha"),
                (pl.col("ic_mean") / (pl.col("ic_std") + 1e-8)).alias("ic_ir")
            ])

            results.append(stat)

        if not results:
            return pl.DataFrame()

        res = pl.concat(results)

        logger.info(f"Computed IC for {len(alpha_cols)} alphas across regimes")

        return res

    def get_best_by_regime(self, ic_df: pl.DataFrame, top_k: int = 5) -> pl.DataFrame:
        """
        获取每个Regime的Top Alpha

        Args:
            ic_df: IC统计结果
            top_k: 每个Regime选多少个

        Returns:
            按Regime分组的Top Alpha
        """
        return (
            ic_df
            .filter(pl.col("ic_mean") > 0)
            .sort(["regime", "ic_mean"], descending=True)
            .groupby("regime")
            .head(top_k)
        )

    def get_report(self, ic_df: pl.DataFrame) -> str:
        """生成Regime IC报告"""
        if ic_df.is_empty():
            return "No data to report"

        lines = []
        lines.append("=" * 80)
        lines.append("IC by Regime Report")
        lines.append("=" * 80)

        regimes = ic_df["regime"].unique().to_list()

        for regime in regimes:
            lines.append(f"\n📊 {regime}:")
            lines.append("-" * 80)

            regime_df = ic_df.filter(ic_df["regime"] == regime)
            sorted_df = regime_df.sort("ic_mean", descending=True).head(5)

            lines.append(f"{'Alpha':<30} {'IC均值':>10} {'IC_IR':>10} {'正率':>10}")
            lines.append("-" * 80)

            for row in sorted_df.iter_rows(named=True):
                ic_ir_val = row['ic_ir'] if row['ic_ir'] is not None else 0.0
                lines.append(
                    f"{row['alpha']:<30} "
                    f"{row['ic_mean']:>10.4f} "
                    f"{ic_ir_val:>10.4f} "
                    f"{row['pos_rate']:>9.1%}"
                )

        return "\n".join(lines)
