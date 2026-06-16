import polars as pl
from typing import List
from core.logger import Logger

logger = Logger.get_logger("cs_alpha_features", "trainhub")


class CrossSectionalAlphaFeatures:

    def build(self, df: pl.DataFrame) -> pl.DataFrame:
        if "date" not in df.columns or "close" not in df.columns:
            logger.warning("Missing date/close for CS alpha features")
            return df

        df = self._add_relative_strength(df)
        df = self._add_dispersion_features(df)
        df = self._add_volume_cs_features(df)
        df = self._add_momentum_cs_features(df)
        df = self._add_volatility_cs_features(df)
        df = self._add_turnover_cs_features(df)
        df = self._add_regime_conditional_alpha(df)
        df = self._add_interaction_alpha(df)

        alpha_cols = [c for c in df.columns if c.startswith("csa_")]
        logger.info(f"  Cross-sectional Alpha features: {len(alpha_cols)}")
        return df

    def _add_relative_strength(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if "return_5d" in df.columns:
            exprs.append(
                (pl.col("return_5d").rank(method="average").over("date")
                 / pl.col("return_5d").count().over("date"))
                .alias("csa_relative_strength_5d")
            )
        elif "close" in df.columns:
            ret5 = pl.col("close").pct_change(5).over("symbol")
            exprs.append(
                (ret5.rank(method="average").over("date")
                 / ret5.count().over("date"))
                .alias("csa_relative_strength_5d")
            )

        if "return_20d" in df.columns:
            exprs.append(
                (pl.col("return_20d").rank(method="average").over("date")
                 / pl.col("return_20d").count().over("date"))
                .alias("csa_relative_strength_20d")
            )
        elif "close" in df.columns:
            ret20 = pl.col("close").pct_change(20).over("symbol")
            exprs.append(
                (ret20.rank(method="average").over("date")
                 / ret20.count().over("date"))
                .alias("csa_relative_strength_20d")
            )

        if "mkt_ret_sma20" in df.columns and "return_5d" in df.columns:
            exprs.append(
                (pl.col("return_5d") - pl.col("mkt_ret_sma20"))
                .rank(method="average").over("date")
                .alias("csa_excess_strength_rank")
            )

        if "return_5d" in df.columns and "return_20d" in df.columns:
            exprs.append(
                (pl.col("return_5d") - pl.col("return_20d"))
                .alias("csa_momentum_acceleration")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _add_dispersion_features(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if "band_width" in df.columns:
            exprs.append(
                pl.col("band_width").std().over("date").alias("csa_bw_dispersion")
            )
            exprs.append(
                (pl.col("band_width") - pl.col("band_width").mean().over("date"))
                .alias("csa_bw_deviation")
            )

        if "adx" in df.columns:
            exprs.append(
                pl.col("adx").std().over("date").alias("csa_adx_dispersion")
            )

        if "vol" in df.columns:
            exprs.append(
                pl.col("vol").std().over("date").alias("csa_vol_dispersion")
            )

        if "rsi1" in df.columns:
            exprs.append(
                pl.col("rsi1").std().over("date").alias("csa_rsi_dispersion")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _add_volume_cs_features(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if "vol" in df.columns and "mavol35" in df.columns:
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(
                vol_ratio.rank(method="average").over("date").alias("csa_volume_ratio_rank")
            )
            exprs.append(
                (vol_ratio - vol_ratio.mean().over("date")).alias("csa_volume_ratio_deviation")
            )

        if "vol" in df.columns:
            exprs.append(
                (pl.col("vol") / (pl.col("vol").mean().over("date") + 1e-10))
                .alias("csa_volume_relative")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _add_momentum_cs_features(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if "dif" in df.columns and "dea" in df.columns:
            macd_hist = pl.col("dif") - pl.col("dea")
            exprs.append(
                macd_hist.rank(method="average").over("date").alias("csa_macd_hist_rank")
            )

        if "pdi" in df.columns and "mdi" in df.columns:
            dmi_spread = pl.col("pdi") - pl.col("mdi")
            exprs.append(
                dmi_spread.rank(method="average").over("date").alias("csa_dmi_spread_rank")
            )

        if "k" in df.columns and "d" in df.columns:
            kd_spread = pl.col("k") - pl.col("d")
            exprs.append(
                kd_spread.rank(method="average").over("date").alias("csa_kd_spread_rank")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _add_volatility_cs_features(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if "band_width" in df.columns:
            exprs.append(
                pl.col("band_width").rank(method="average").over("date").alias("csa_bandwidth_rank")
            )

        if "bb" in df.columns:
            exprs.append(
                (pl.col("bb") - 0.5).rank(method="average").over("date").alias("csa_bb_position_rank")
            )

        if "cci" in df.columns:
            exprs.append(
                pl.col("cci").rank(method="average").over("date").alias("csa_cci_rank")
            )

        if "adtm" in df.columns:
            exprs.append(
                pl.col("adtm").rank(method="average").over("date").alias("csa_adtm_rank")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def get_feature_columns(self, df: pl.DataFrame = None) -> List[str]:
        if df is not None:
            return [c for c in df.columns if c.startswith("csa_")]
        return [
            "csa_relative_strength_5d", "csa_relative_strength_20d",
            "csa_excess_strength_rank", "csa_momentum_acceleration",
            "csa_bw_dispersion", "csa_bw_deviation",
            "csa_adx_dispersion", "csa_vol_dispersion", "csa_rsi_dispersion",
            "csa_volume_ratio_rank", "csa_volume_ratio_deviation", "csa_volume_relative",
            "csa_macd_hist_rank", "csa_dmi_spread_rank", "csa_kd_spread_rank",
            "csa_bandwidth_rank", "csa_bb_position_rank", "csa_cci_rank", "csa_adtm_rank",
        ]

    def _add_turnover_cs_features(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if "vol" in df.columns:
            exprs.append(
                pl.col("vol").rank(method="average").over("date").alias("csa_vol_rank")
            )
            exprs.append(
                (pl.col("vol").rank(method="average").over("date")
                 / (pl.col("vol").count().over("date") + 1e-10))
                .alias("csa_vol_pctrank")
            )

        if "mavol5" in df.columns:
            exprs.append(
                pl.col("mavol5").rank(method="average").over("date").alias("csa_mavol5_rank")
            )

        if "mavol35" in df.columns:
            exprs.append(
                pl.col("mavol35").rank(method="average").over("date").alias("csa_mavol35_rank")
            )

        if all(c in df.columns for c in ["vol", "mavol35"]):
            turnover_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(
                turnover_ratio.rank(method="average").over("date").alias("csa_turnover_ratio_rank")
            )

        if "close" in df.columns and "vol" in df.columns:
            amount_proxy = pl.col("close") * pl.col("vol")
            exprs.append(
                amount_proxy.rank(method="average").over("date").alias("csa_amount_rank")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _add_regime_conditional_alpha(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if "regime_trend" not in df.columns:
            return df

        if "vol" in df.columns and "mavol35" in df.columns:
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(
                pl.when(pl.col("regime_trend") == 2)
                .then(vol_ratio.rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_vol_rank_bull")
            )
            exprs.append(
                pl.when(pl.col("regime_trend") == 0)
                .then(vol_ratio.rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_vol_rank_bear")
            )

        if "rsi1" in df.columns:
            exprs.append(
                pl.when(pl.col("regime_trend") == 2)
                .then(pl.col("rsi1").rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_rsi_rank_bull")
            )
            exprs.append(
                pl.when(pl.col("regime_trend") == 0)
                .then(pl.col("rsi1").rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_rsi_rank_bear")
            )

        if "return_5d" in df.columns:
            exprs.append(
                pl.when(pl.col("regime_trend") == 2)
                .then(pl.col("return_5d").rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_ret5_rank_bull")
            )
            exprs.append(
                pl.when(pl.col("regime_trend") == 0)
                .then(pl.col("return_5d").rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_ret5_rank_bear")
            )

        if "band_width" in df.columns:
            exprs.append(
                pl.when(pl.col("regime_trend") == 2)
                .then(pl.col("band_width").rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_bw_rank_bull")
            )
            exprs.append(
                pl.when(pl.col("regime_trend") == 0)
                .then(pl.col("band_width").rank(method="average").over("date"))
                .otherwise(pl.lit(None))
                .alias("csa_bw_rank_bear")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _add_interaction_alpha(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []

        if all(c in df.columns for c in ["vol", "mavol35", "band_width"]):
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(
                (vol_ratio * pl.col("band_width")).rank(method="average").over("date")
                .alias("csa_vol_x_bw")
            )

        if all(c in df.columns for c in ["rsi1", "adx"]):
            exprs.append(
                (pl.col("rsi1") * pl.col("adx")).rank(method="average").over("date")
                .alias("csa_rsi_x_adx")
            )

        if all(c in df.columns for c in ["dif", "dea", "vol", "mavol35"]):
            macd_spread = pl.col("dif") - pl.col("dea")
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(
                (macd_spread * vol_ratio).rank(method="average").over("date")
                .alias("csa_macd_x_vol")
            )

        if all(c in df.columns for c in ["pdi", "mdi", "band_width"]):
            dmi_spread = pl.col("pdi") - pl.col("mdi")
            exprs.append(
                (dmi_spread * pl.col("band_width")).rank(method="average").over("date")
                .alias("csa_dmi_x_bw")
            )

        if all(c in df.columns for c in ["k", "d", "vol", "mavol35"]):
            kd_spread = pl.col("k") - pl.col("d")
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(
                (kd_spread * vol_ratio).rank(method="average").over("date")
                .alias("csa_kd_x_vol")
            )

        if all(c in df.columns for c in ["cci", "adx"]):
            exprs.append(
                (pl.col("cci") * pl.col("adx")).rank(method="average").over("date")
                .alias("csa_cci_x_adx")
            )

        if "regime_trend" in df.columns and "vol" in df.columns and "mavol35" in df.columns:
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(
                (vol_ratio * pl.col("regime_trend").cast(pl.Float64)).rank(method="average").over("date")
                .alias("csa_vol_x_regime")
            )

        if "regime_trend" in df.columns and "return_5d" in df.columns:
            exprs.append(
                (pl.col("return_5d") * pl.col("regime_trend").cast(pl.Float64)).rank(method="average").over("date")
                .alias("csa_ret_x_regime")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df
