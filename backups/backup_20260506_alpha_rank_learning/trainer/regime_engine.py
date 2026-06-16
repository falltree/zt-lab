import polars as pl
from typing import Optional, Dict
from utils.logger import AlphaLogger

logger = AlphaLogger('regime_engine')


class RegimeEngine:
    """
    市场状态识别引擎 - 识别市场处于哪种状态

    三类状态：
    1. TREND（趋势）- ADX > 25
    2. RANGE（震荡）- 默认状态
    3. HIGH_VOL（高波动）- 波动率高于20日均值

    使用方式：
        engine = RegimeEngine()
        regime_df = engine.detect(df)
    """

    def __init__(self, adx_threshold: int = 25, vol_window: int = 20):
        self.adx_threshold = adx_threshold
        self.vol_window = vol_window

    def detect(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        识别市场状态（修复版：更真实的Regime分布）

        Args:
            df: 包含return_1d和adx的数据

        Returns:
            包含date和regime列的DataFrame
        """
        logger.info("Detecting market regimes...")

        # === 横截面统计（每日）===
        daily = df.group_by("date").agg([
            pl.mean("return_1d").alias("mkt_ret"),
            pl.std("return_1d").alias("mkt_vol"),
            (pl.col("adx") > self.adx_threshold).cast(pl.Int8).sum().alias("trend_count"),
            pl.count("symbol_index").alias("total_count")
        ]).sort("date")

        # 计算趋势强度比例
        daily = daily.with_columns([
            (pl.col("trend_count") / pl.col("total_count")).alias("trend_strength")
        ])

        # === 计算波动率阈值 ===
        daily = daily.with_columns([
            pl.col("mkt_vol").rolling_mean(self.vol_window).alias("vol_ma"),
            pl.col("mkt_vol").rolling_std(self.vol_window).alias("vol_std")
        ])

        # === 计算波动率阈值：均值 + 1倍标准差 ===
        daily = daily.with_columns([
            (pl.col("vol_ma") + pl.col("vol_std")).alias("vol_threshold")
        ])

        # === Regime判定（修复版）===
        daily = daily.with_columns([
            pl.when(pl.col("trend_strength") > 0.7).then(pl.lit("TREND"))
            .when(pl.col("mkt_vol") > pl.col("vol_threshold")).then(pl.lit("HIGH_VOL"))
            .otherwise(pl.lit("RANGE"))
            .alias("regime")
        ])

        # === 统计各状态天数 ===
        regime_counts = daily.group_by("regime").agg(pl.count("date").alias("days"))
        total_days = regime_counts.select(pl.sum("days")).item()

        for row in regime_counts.iter_rows(named=True):
            pct = (row["days"] / total_days) * 100
            logger.info(f"  {row['regime']}: {row['days']} days ({pct:.1f}%)")

        logger.info(f"Regime distribution: {dict(zip(regime_counts['regime'].to_list(), regime_counts['days'].to_list()))}")

        return daily.select(["date", "regime"])

    def get_regime_stats(self, df: pl.DataFrame) -> pl.DataFrame:
        """获取Regime统计信息"""
        regime_df = self.detect(df)
        return regime_df.group_by("regime").agg([
            pl.count("date").alias("days"),
            pl.count("date").alias("pct") / regime_df.height
        ])

    def plot_regime(self, df: pl.DataFrame):
        """简单打印Regime分布"""
        stats = self.get_regime_stats(df)
        print("\n" + "=" * 50)
        print("Regime Distribution")
        print("=" * 50)
        for row in stats.iter_rows(named=True):
            print(f"{row['regime']}: {row['days']} days ({row['pct']:.1%})")
