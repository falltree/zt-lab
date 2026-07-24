import polars as pl
from typing import List, Dict
from core.logger import Logger

logger = Logger.get_logger("event_engine", "trainhub")


class EventEngine:

    def generate(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.sort(["symbol", "date"])
        df = self._build_primitives(df)
        df = self._build_zlcc_primitives(df)
        df = self._build_dxqr_primitives(df)
        df = self._build_events(df)
        df = self._build_zlcc_events(df)
        df = self._build_dxqr_events(df)
        df = self._build_combo_events(df)
        ev_cols = [c for c in df.columns if c.startswith("ev_")]
        logger.info(f"Generated {len(ev_cols)} structural change events")
        return df

    def get_event_columns(self) -> List[str]:
        return [
            "ev_vol_compression_breakout",
            "ev_boll_expansion_return",
            "ev_volume_price_diverge_down",
            "ev_zl_dump_reversal",
            "ev_zl_streak_down",
            "ev_zl_streak_down_oversold",
            "ev_zl_panic_dump_reversal",
            "ev_zl6_accum_qd_breakout",
            "ev_zl3_accum_qd_breakout",
            "ev_dxqr_bottom_diverge",
            "ev_combo_dump_rev_rsi_adtm",
            "ev_combo_dump_rev_bb_dmi",
            "ev_combo_streak_down_golden",
            "ev_combo_streak_down_zd_low",
            "ev_combo_bottom_div_rsi_bb",
            "ev_combo_jsd_cross_streak_adtm",
        ]

    # ================================================================
    # Layer 1: Behavior Primitives
    # ================================================================

    def _build_primitives(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)

        if "close" in avail:
            ret = pl.col("close").pct_change().over("symbol")
            exprs.append(ret.alias("_ret"))

        if "vol" in avail and "mavol35" in avail:
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1e-10)
            exprs.append(vol_ratio.alias("_vol_ratio"))
            exprs.append(vol_ratio.rolling_std(10).over("symbol").alias("_vol_ratio_std"))

        if "band_width" in avail:
            bw = pl.col("band_width")
            exprs.append(bw.alias("_bw"))
            exprs.append(bw.rolling_mean(10).over("symbol").alias("_bw_sma10"))
            exprs.append(bw.rolling_mean(20).over("symbol").alias("_bw_sma20"))
            exprs.append((bw / (bw.rolling_mean(20).over("symbol") + 1e-10)).alias("_bw_ratio"))

        if "rsi1" in avail:
            rsi = pl.col("rsi1")
            exprs.append(rsi.alias("_rsi"))
            exprs.append(rsi.diff().over("symbol").alias("_rsi_delta"))
            exprs.append(rsi.diff().over("symbol").rolling_mean(5).over("symbol").alias("_rsi_accel"))

        if "adx" in avail:
            adx = pl.col("adx")
            exprs.append(adx.alias("_adx"))
            exprs.append(adx.diff().over("symbol").alias("_adx_delta"))

        if "k" in avail and "d" in avail:
            kd_spread = pl.col("k") - pl.col("d")
            exprs.append(kd_spread.alias("_kd_spread"))
            exprs.append(kd_spread.diff().over("symbol").alias("_kd_spread_delta"))

        if "dif" in avail and "dea" in avail:
            macd_hist = pl.col("dif") - pl.col("dea")
            exprs.append(macd_hist.alias("_macd_hist"))
            exprs.append(macd_hist.diff().over("symbol").alias("_macd_hist_delta"))

        if "pdi" in avail and "mdi" in avail:
            dmi_spread = pl.col("pdi") - pl.col("mdi")
            exprs.append(dmi_spread.alias("_dmi_spread"))
            exprs.append(dmi_spread.diff().over("symbol").alias("_dmi_spread_delta"))

        if "bb" in avail:
            exprs.append(pl.col("bb").alias("_bb"))
            exprs.append(pl.col("bb").diff().over("symbol").alias("_bb_delta"))

        if "cci" in avail:
            exprs.append(pl.col("cci").alias("_cci"))
            exprs.append(pl.col("cci").diff().over("symbol").alias("_cci_delta"))

        if exprs:
            df = df.with_columns(exprs)
        return df

    # ================================================================
    # Layer 2: Event Templates (primitive combinations → structural changes)
    # ================================================================

    def _build_events(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)

        exprs.extend(self._volatility_regime_shift(avail))
        exprs.extend(self._boll_expansion_return_only(avail))
        exprs.extend(self._volume_price_diverge_down_only(avail))

        if exprs:
            df = df.with_columns(exprs)
        return df

    # --- Volatility Regime Shift ---

    def _volatility_regime_shift(self, avail: set) -> List[pl.Expr]:
        exprs = []

        if all(c in avail for c in ["_bw", "_bw_sma20", "_vol_ratio"]):
            compression = (pl.col("_bw") < pl.col("_bw_sma20") * 0.7)
            expansion_now = (pl.col("_bw") > pl.col("_bw_sma20").shift(1).over("symbol") * 1.3)
            was_compressed = (pl.col("_bw").shift(1).over("symbol") < pl.col("_bw_sma20").shift(1).over("symbol") * 0.7)
            vol_surge = (pl.col("_vol_ratio") > 1.5)

            exprs.append(
                (was_compressed & expansion_now & vol_surge).cast(pl.Int8).alias("ev_vol_compression_breakout")
            )

        return exprs

    # --- Trend Exhaustion ---

    def _boll_expansion_return_only(self, avail: set) -> List[pl.Expr]:
        exprs = []
        if all(c in avail for c in ["_bw_ratio", "_bb"]):
            was_expanded = (pl.col("_bw_ratio").shift(1).over("symbol") > 1.3)
            band_contracting = (pl.col("_bw_ratio") < pl.col("_bw_ratio").shift(1).over("symbol") * 0.85)
            returning_middle = (pl.col("_bb") > 0.35) & (pl.col("_bb") < 0.65)
            exprs.append(
                (was_expanded & band_contracting & returning_middle).cast(pl.Int8)
                .alias("ev_boll_expansion_return")
            )
        return exprs

    def _volume_price_diverge_down_only(self, avail: set) -> List[pl.Expr]:
        exprs = []
        if all(c in avail for c in ["_ret", "_vol_ratio"]):
            price_down_3d = (pl.col("_ret").rolling_sum(3).over("symbol") < -0.02)
            vol_rising_3d = (pl.col("_vol_ratio").rolling_mean(3).over("symbol") > 1.3)
            exprs.append(
                (price_down_3d & vol_rising_3d).cast(pl.Int8).alias("ev_volume_price_diverge_down")
            )
        return exprs

    # ================================================================
    # ZLCC (主力持仓) Primitives
    # ================================================================

    def _build_zlcc_primitives(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)
        zl_cols = [c for c in ["zl1", "zl2", "zl3", "zl6", "zl12"] if c in avail]

        for zl in zl_cols:
            exprs.append(pl.col(zl).diff().over("symbol").alias(f"_{zl}_diff"))
            exprs.append(pl.col(zl).shift(1).over("symbol").alias(f"_{zl}_prev"))

        if len(zl_cols) >= 3:
            zl_std = pl.concat_list([pl.col(c) for c in zl_cols]).list.std()
            exprs.append(zl_std.alias("_zl_spread"))
            exprs.append(zl_std.rolling_mean(5).over("symbol").alias("_zl_spread_sma5"))

            pos_count = pl.lit(0)
            for c in zl_cols:
                pos_count = pos_count + (pl.col(c) > 0).cast(pl.Int32)
            exprs.append(pos_count.alias("_zl_pos_count"))
            exprs.append(pos_count.shift(1).over("symbol").alias("_zl_pos_count_prev"))

        if exprs:
            df = df.with_columns(exprs)
        return df

    # ================================================================
    # ZLCC Events (主力资金行为事件)
    # ================================================================

    def _build_zlcc_events(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)
        diff_cols = [c for c in ["zl1", "zl2", "zl3", "zl6", "zl12"] if f"_{c}_diff" in avail]

        if diff_cols and "_ret" in avail:
            exprs.extend(self._zlcc_reversal(avail, diff_cols))
        if diff_cols:
            exprs.extend(self._zlcc_streak(avail, diff_cols))
        if all(c in avail for c in ["zl6", "zl3", "qd", "sd"]):
            exprs.extend(self._zlcc_solo_turn_qd_breakout(avail))

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _zlcc_streak(self, avail, diff_cols) -> List[pl.Expr]:
        exprs = []
        if len(diff_cols) >= 3:
            streak_down_count = pl.lit(0)
            for zl in diff_cols:
                d = pl.col(f"_{zl}_diff")
                down3 = (d < 0) & (d.shift(1).over("symbol") < 0) & (d.shift(2).over("symbol") < 0)
                streak_down_count = streak_down_count + down3.cast(pl.Int32)
            exprs.append((streak_down_count >= 2).cast(pl.Int8).alias("ev_zl_streak_down"))
        return exprs

    def _zlcc_reversal(self, avail, diff_cols) -> List[pl.Expr]:
        exprs = []
        if "_ret" in avail and len(diff_cols) >= 3:
            dump_any = pl.lit(False)
            surge_any = pl.lit(False)
            for zl in diff_cols:
                threshold = pl.col(f"_{zl}_diff").abs().rolling_mean(20).over("symbol") * 2.0
                dump_any = dump_any | (pl.col(f"_{zl}_diff") < -threshold)
                surge_any = surge_any | (pl.col(f"_{zl}_diff") > threshold)

            ret_5d = pl.col("_ret").rolling_sum(5).over("symbol")
            price_dropped = (ret_5d < -0.03)
            price_risen = (ret_5d > 0.03)

            exprs.append(
                (dump_any & price_dropped).cast(pl.Int8).alias("ev_zl_dump_reversal")
            )

        if "_ret" in avail and len(diff_cols) >= 3:
            streak_down_count = pl.lit(0)
            for zl in diff_cols:
                d = pl.col(f"_{zl}_diff")
                down3 = (d < 0) & (d.shift(1).over("symbol") < 0) & (d.shift(2).over("symbol") < 0)
                streak_down_count = streak_down_count + down3.cast(pl.Int32)

            ret_10d = pl.col("_ret").rolling_sum(10).over("symbol")
            oversold = (ret_10d < -0.05)

            exprs.append(
                ((streak_down_count >= 2) & oversold).cast(pl.Int8).alias("ev_zl_streak_down_oversold")
            )

        if all(c in avail for c in ["_zl1_prev", "_zl2_prev", "_zl3_prev", "_zl6_prev", "_zl12_prev"]):
            pos2neg_count = pl.lit(0)
            for zl in ["zl1", "zl2", "zl3", "zl6", "zl12"]:
                pos2neg_count = pos2neg_count + (
                    (pl.col(f"_{zl}_prev") > 0) & (pl.col(zl) < 0)
                ).cast(pl.Int32)
            if "_ret" in avail:
                ret_5d = pl.col("_ret").rolling_sum(5).over("symbol")
                price_dropped = (ret_5d < -0.02)
                exprs.append(
                    ((pos2neg_count >= 3) & price_dropped).cast(pl.Int8).alias("ev_zl_panic_dump_reversal")
                )

        return exprs

    def _zlcc_solo_turn_qd_breakout(self, avail) -> List[pl.Expr]:
        exprs = []
        zl6_chg10 = pl.col("zl6") - pl.col("zl6").shift(10).over("symbol")
        zl3_chg10 = pl.col("zl3") - pl.col("zl3").shift(10).over("symbol")
        zl1_chg10 = pl.col("zl1") - pl.col("zl1").shift(10).over("symbol") if "zl1" in avail else None
        zl2_chg10 = pl.col("zl2") - pl.col("zl2").shift(10).over("symbol") if "zl2" in avail else None
        zl12_chg10 = pl.col("zl12") - pl.col("zl12").shift(10).over("symbol") if "zl12" in avail else None
        qd_prev = pl.col("qd").shift(1).over("symbol")
        sd_prev = pl.col("sd").shift(1).over("symbol")

        qd_breakout = (qd_prev < 25) & (pl.col("qd") >= 25)
        sd_rising = (pl.col("sd") > sd_prev)

        zl6_accum = (zl6_chg10 > 0)
        others_stable_6 = pl.lit(True)
        if zl1_chg10 is not None:
            others_stable_6 = others_stable_6 & (zl1_chg10.abs() < zl6_chg10.abs() * 0.3)
        if zl2_chg10 is not None:
            others_stable_6 = others_stable_6 & (zl2_chg10.abs() < zl6_chg10.abs() * 0.3)
        if zl12_chg10 is not None:
            others_stable_6 = others_stable_6 & (zl12_chg10.abs() < zl6_chg10.abs() * 0.3)

        exprs.append(
            (zl6_accum & others_stable_6 & qd_breakout & sd_rising).cast(pl.Int8).alias("ev_zl6_accum_qd_breakout")
        )

        zl3_accum = (zl3_chg10 > 0)
        others_stable_3 = pl.lit(True)
        if zl1_chg10 is not None:
            others_stable_3 = others_stable_3 & (zl1_chg10.abs() < zl3_chg10.abs() * 0.3)
        if zl2_chg10 is not None:
            others_stable_3 = others_stable_3 & (zl2_chg10.abs() < zl3_chg10.abs() * 0.3)
        if zl12_chg10 is not None:
            others_stable_3 = others_stable_3 & (zl12_chg10.abs() < zl3_chg10.abs() * 0.3)

        exprs.append(
            (zl3_accum & others_stable_3 & qd_breakout & sd_rising).cast(pl.Int8).alias("ev_zl3_accum_qd_breakout")
        )

        return exprs

    # ================================================================
    # DXQR (趋势强度) Primitives
    # ================================================================

    def _build_dxqr_primitives(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)
        dxqr_cols = [c for c in ["qd", "jqd"] if c in avail]
        for col in dxqr_cols:
            exprs.append(pl.col(col).shift(1).over("symbol").alias(f"_{col}_prev"))
        if exprs:
            df = df.with_columns(exprs)
        return df

    def _build_dxqr_events(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)
        if all(c in avail for c in ["qd", "jqd", "_jqd_prev"]):
            qd_oversold = (pl.col("qd") < 20)
            jqd_turning_positive = (pl.col("_jqd_prev") < 0) & (pl.col("jqd") > 0)
            exprs.append(
                (qd_oversold & jqd_turning_positive).cast(pl.Int8).alias("ev_dxqr_bottom_diverge")
            )
        if exprs:
            df = df.with_columns(exprs)
        return df

    # ================================================================
    # Combo Events (多因子共振组合事件)
    # ================================================================

    def _build_combo_events(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)

        has_dump_rev = "ev_zl_dump_reversal" in avail
        has_streak_down_oversold = "ev_zl_streak_down_oversold" in avail
        has_streak_down = "ev_zl_streak_down" in avail
        has_bottom_div = "ev_dxqr_bottom_diverge" in avail
        has_rsi = "rsi1" in avail
        has_adtm = "adtm" in avail
        has_bb = "bb" in avail
        has_pdi = "pdi" in avail
        has_mdi = "mdi" in avail
        has_zd = "zd" in avail

        if has_dump_rev and has_rsi and has_adtm:
            exprs.append(
                (
                    (pl.col("ev_zl_dump_reversal") == 1)
                    & (pl.col("rsi1") < 30)
                    & (pl.col("adtm") < -0.3)
                ).cast(pl.Int8).alias("ev_combo_dump_rev_rsi_adtm")
            )

        if has_dump_rev and has_bb and has_pdi and has_mdi:
            exprs.append(
                (
                    (pl.col("ev_zl_dump_reversal") == 1)
                    & (pl.col("bb") < 0.3)
                    & (pl.col("pdi") < pl.col("mdi"))
                ).cast(pl.Int8).alias("ev_combo_dump_rev_bb_dmi")
            )

        if has_streak_down_oversold and has_zd:
            exprs.append(
                (
                    (pl.col("ev_zl_streak_down_oversold") == 1)
                    & (pl.col("zd") < 20)
                    & (pl.col("zd") > pl.col("zd").shift(1).over("symbol"))
                ).cast(pl.Int8).alias("ev_combo_streak_down_zd_low")
            )

        if has_streak_down and has_bottom_div:
            exprs.append(
                (
                    (pl.col("ev_zl_streak_down") == 1)
                    & (pl.col("ev_dxqr_bottom_diverge") == 1)
                ).cast(pl.Int8).alias("ev_combo_streak_down_golden")
            )

        if has_bottom_div and has_rsi and has_bb:
            exprs.append(
                (
                    (pl.col("ev_dxqr_bottom_diverge") == 1)
                    & (pl.col("rsi1") < 30)
                    & (pl.col("bb") < 0.2)
                ).cast(pl.Int8).alias("ev_combo_bottom_div_rsi_bb")
            )

        if has_streak_down and has_adtm:
            exprs.append(
                (
                    (pl.col("ev_zl_streak_down") == 1)
                    & (pl.col("adtm") < -0.3)
                ).cast(pl.Int8).alias("ev_combo_jsd_cross_streak_adtm")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df
