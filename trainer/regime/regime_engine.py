import numpy as np
import polars as pl
from typing import Dict
from core.logger import Logger

logger = Logger.get_logger("regime_engine", "trainhub")


class RegimeEngine:

    def __init__(self, ma_short: int = 5, ma_mid: int = 20, ma_long: int = 60,
                 vol_window: int = 20, vol_percentile_high: float = 0.6):
        self.ma_short = ma_short
        self.ma_mid = ma_mid
        self.ma_long = ma_long
        self.vol_window = vol_window
        self.vol_percentile_high = vol_percentile_high

    def detect(self, df: pl.DataFrame) -> pl.DataFrame:
        logger.info("Detecting market regimes (MA-cross + vol percentile)...")

        if "close" not in df.columns:
            logger.error("DataFrame must contain 'close' column")
            return pl.DataFrame()

        daily = df.group_by("date").agg([
            pl.col("close").pct_change().median().alias("mkt_ret"),
            pl.col("close").pct_change().std().alias("mkt_vol"),
        ]).sort("date")

        mkt_ret = daily["mkt_ret"].fill_null(0).to_numpy()
        cum_ret = np.cumprod(1.0 + mkt_ret)
        daily = daily.with_columns(pl.Series("proxy_index", cum_ret))

        daily = daily.with_columns([
            pl.col("proxy_index").rolling_mean(self.ma_short).alias("ma_short"),
            pl.col("proxy_index").rolling_mean(self.ma_mid).alias("ma_mid"),
            pl.col("proxy_index").rolling_mean(self.ma_long).alias("ma_long"),
            pl.col("mkt_ret").rolling_std(self.vol_window).alias("realized_vol"),
        ])

        daily = daily.with_columns(
            pl.when(
                (pl.col("ma_short") > pl.col("ma_mid")) &
                (pl.col("ma_mid") > pl.col("ma_long"))
            )
            .then(pl.lit("BULL"))
            .when(
                (pl.col("ma_short") < pl.col("ma_mid")) &
                (pl.col("ma_mid") < pl.col("ma_long"))
            )
            .then(pl.lit("BEAR"))
            .otherwise(pl.lit("SIDEWAYS"))
            .alias("regime")
        )

        regime_counts = daily.group_by("regime").agg(pl.len().alias("days"))
        total_days = regime_counts.select(pl.sum("days")).item()

        for row in regime_counts.iter_rows(named=True):
            pct = (row["days"] / total_days) * 100
            logger.info(f"  {row['regime']}: {row['days']} days ({pct:.1f}%)")

        return daily.select(["date", "regime"])

    def get_regime_stats(self, df: pl.DataFrame) -> pl.DataFrame:
        regime_df = self.detect(df)
        total = regime_df.height
        return regime_df.group_by("regime").agg([
            pl.len().alias("days"),
            (pl.len() / total).alias("pct"),
        ])
