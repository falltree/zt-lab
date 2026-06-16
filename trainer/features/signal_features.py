import polars as pl
from typing import List
from core.logger import Logger

logger = Logger.get_logger("signal_features", "trainhub")


class SignalFeatures:

    def build(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.sort(["symbol", "date"])

        exprs = []
        exprs.extend(self._build_volatility_structure(df))
        exprs.extend(self._build_trend_structure(df))
        exprs.extend(self._build_momentum_structure(df))
        exprs.extend(self._build_liquidity_structure(df))
        exprs.extend(self._build_price_structure(df))
        exprs.extend(self._build_cross_dimension(df))

        if exprs:
            df = df.with_columns(exprs)
            logger.info(f"Generated {len(exprs)} continuous signal features")

        df = self._add_event_freshness(df)
        df = self._add_semantic_combinations(df)

        return df

    # --- Volatility Structure ---

    def _build_volatility_structure(self, df: pl.DataFrame) -> List[pl.Expr]:
        exprs = []
        avail = set(df.columns)

        if "band_width" in avail:
            bw = pl.col("band_width")
            bw_sma20 = bw.rolling_mean(20).over("symbol")
            exprs.append((bw / (bw_sma20 + 1e-10)).alias("sig_bw_compression_ratio"))
            exprs.append(bw.diff().over("symbol").alias("sig_bw_change"))
            exprs.append(bw.diff().over("symbol").rolling_mean(5).over("symbol").alias("sig_bw_accel"))
            exprs.append((bw.rolling_min(20).over("symbol") / (bw.rolling_max(20).over("symbol") + 1e-10)).alias("sig_bw_range_ratio"))

        return exprs

    # --- Trend Structure ---

    def _build_trend_structure(self, df: pl.DataFrame) -> List[pl.Expr]:
        exprs = []
        avail = set(df.columns)

        if "adx" in avail:
            adx = pl.col("adx")
            exprs.append(adx.diff().over("symbol").alias("sig_adx_momentum"))
            exprs.append((adx.rolling_mean(5).over("symbol") - adx.rolling_mean(20).over("symbol")).alias("sig_adx_acceleration"))

        if "pdi" in avail and "mdi" in avail:
            spread = pl.col("pdi") - pl.col("mdi")
            exprs.append(spread.alias("sig_dmi_spread"))
            exprs.append(spread.diff().over("symbol").alias("sig_dmi_spread_change"))
            exprs.append(spread.diff().over("symbol").rolling_mean(3).over("symbol").alias("sig_dmi_spread_accel"))

        if "close" in avail:
            ret5 = pl.col("close").pct_change(5).over("symbol")
            ret20 = pl.col("close").pct_change(20).over("symbol")
            exprs.append((ret5 - ret20).alias("sig_momentum_acceleration"))

        return exprs

    # --- Momentum Structure ---

    def _build_momentum_structure(self, df: pl.DataFrame) -> List[pl.Expr]:
        exprs = []
        avail = set(df.columns)

        if "dif" in avail and "dea" in avail:
            hist = pl.col("dif") - pl.col("dea")
            exprs.append(hist.diff().over("symbol").alias("sig_macd_hist_change"))
            exprs.append(hist.diff().over("symbol").rolling_mean(3).over("symbol").alias("sig_macd_hist_accel"))

        if "k" in avail and "d" in avail:
            kd = pl.col("k") - pl.col("d")
            exprs.append(kd.diff().over("symbol").alias("sig_kd_spread_change"))

        if "rsi1" in avail:
            rsi = pl.col("rsi1")
            exprs.append(rsi.diff().over("symbol").alias("sig_rsi_change"))
            exprs.append(rsi.diff().over("symbol").rolling_mean(5).over("symbol").alias("sig_rsi_accel"))

        return exprs

    # --- Liquidity Structure ---

    def _build_liquidity_structure(self, df: pl.DataFrame) -> List[pl.Expr]:
        exprs = []
        avail = set(df.columns)

        if "vol" in avail and "mavol35" in avail:
            vr = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(vr.alias("sig_vol_ratio"))
            exprs.append(vr.diff().over("symbol").alias("sig_vol_ratio_change"))
            exprs.append(vr.rolling_std(10).over("symbol").alias("sig_vol_stability"))

        if "vol" in avail and "close" in avail:
            vwap_dev = (pl.col("close") * pl.col("vol")).rolling_mean(10).over("symbol") / (pl.col("vol").rolling_mean(10).over("symbol") + 1e-10)
            exprs.append((pl.col("close") / (vwap_dev + 1e-10) - 1.0).alias("sig_vwap_deviation"))

        return exprs

    # --- Price Structure ---

    def _build_price_structure(self, df: pl.DataFrame) -> List[pl.Expr]:
        exprs = []
        avail = set(df.columns)

        if "bb" in avail:
            bb = pl.col("bb")
            exprs.append(bb.diff().over("symbol").alias("sig_bb_position_change"))
            exprs.append(bb.diff().over("symbol").rolling_mean(3).over("symbol").alias("sig_bb_position_accel"))

        if "cci" in avail:
            cci = pl.col("cci")
            exprs.append(cci.diff().over("symbol").alias("sig_cci_change"))

        return exprs

    # --- Cross-Dimension ---

    def _build_cross_dimension(self, df: pl.DataFrame) -> List[pl.Expr]:
        exprs = []
        avail = set(df.columns)

        if all(c in avail for c in ["vol", "mavol35", "band_width"]):
            vr = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            bw = pl.col("band_width")
            exprs.append((vr * bw).alias("sig_vol_x_volatility"))

        if all(c in avail for c in ["rsi1", "adx"]):
            exprs.append((pl.col("rsi1").diff().over("symbol") * pl.col("adx").diff().over("symbol")).alias("sig_rsi_x_adx_change"))

        if all(c in avail for c in ["bb", "vol", "mavol35"]):
            vr = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append((pl.col("bb").diff().over("symbol") * vr.diff().over("symbol")).alias("sig_position_x_volume_change"))

        return exprs

    # --- Event Freshness ---

    def _add_event_freshness(self, df: pl.DataFrame) -> pl.DataFrame:
        ev_cols = [c for c in df.columns if c.startswith("ev_")]
        if not ev_cols:
            return df

        exprs = []
        for ev in ev_cols:
            decay = (
                pl.col(ev).cast(pl.Float64)
                .rolling_sum(window_size=5)
                .over("symbol")
                / 5.0
            ).alias(f"fresh_{ev}")
            exprs.append(decay)

        if exprs:
            df = df.with_columns(exprs)
            logger.info(f"Generated {len(exprs)} event freshness features")

        return df

    # --- Semantic Combinations ---

    def _add_semantic_combinations(self, df: pl.DataFrame) -> pl.DataFrame:
        avail = set(df.columns)
        exprs = []

        if all(c in avail for c in ["sig_bw_compression_ratio", "sig_vol_ratio"]):
            exprs.append(
                (pl.col("sig_bw_compression_ratio") * pl.col("sig_vol_ratio")).alias("combo_squeeze_breakout")
            )

        if all(c in avail for c in ["sig_dmi_spread_accel", "sig_vol_ratio"]):
            exprs.append(
                (pl.col("sig_dmi_spread_accel").clip(-5, 5) * pl.col("sig_vol_ratio")).alias("combo_trend_volume_shift")
            )

        if all(c in avail for c in ["sig_rsi_accel", "sig_macd_hist_accel"]):
            exprs.append(
                (pl.col("sig_rsi_accel").clip(-5, 5) * pl.col("sig_macd_hist_accel").clip(-1, 1)).alias("combo_momentum_convergence")
            )

        if all(c in avail for c in ["sig_vol_stability", "sig_bw_accel"]):
            exprs.append(
                (pl.col("sig_vol_stability") * pl.col("sig_bw_accel").clip(-1, 1)).alias("combo_vol_regime_shift")
            )

        if all(c in avail for c in ["sig_vwap_deviation", "sig_vol_ratio_change"]):
            exprs.append(
                (pl.col("sig_vwap_deviation") * pl.col("sig_vol_ratio_change").clip(-3, 3)).alias("combo_smart_money_flow")
            )

        if all(c in avail for c in ["sig_bb_position_accel", "sig_vol_x_volatility"]):
            exprs.append(
                (pl.col("sig_bb_position_accel").clip(-1, 1) * pl.col("sig_vol_x_volatility")).alias("combo_position_vol_structure")
            )

        if exprs:
            df = df.with_columns(exprs)
            logger.info(f"Generated {len(exprs)} semantic combination features")

        return df

    def get_signal_columns(self, df: pl.DataFrame) -> List[str]:
        prefixes = ("sig_", "fresh_", "combo_")
        return [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
