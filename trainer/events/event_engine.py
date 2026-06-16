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
            # === Volatility Events ===
            "ev_vol_compression_breakout",
            "ev_boll_expansion_return",
            "ev_volume_price_diverge_down",
            # === ZLCC 状态转移事件 ===
            "ev_zl_cross_up_single",       # 单个zl上穿0
            "ev_zl_cross_up_multi",        # 多个zl上穿0
            "ev_zl_converging",            # zl从离散变收敛
            "ev_zl_consensus_up",          # zl一致向上
            "ev_zl_cross_converging",      # 上穿0 + 收敛
            "ev_zl_cross_consensus",       # 上穿0 + 一致向上
            "ev_zl_bullish_regime",        # 牛市信号
            "ev_zl_activation",            # 潜在启动
            # === ZLCC Solo Breakout (主力单独吸筹) ===
            "ev_zl_solo_breakout",         # zl3/zl6大幅上涨 + 其他稳定 + qd突破
            # === DXQR Events ===
            "ev_dxqr_bottom_diverge",
            # === Combo Events ===
            "ev_combo_zl_cross_diverge",
            "ev_combo_zl_converge_diverge",
            "ev_combo_zl_cross_rsi_oversold",
            "ev_combo_zl_converge_rsi",
            "ev_combo_zl_consensus_boll",
            "ev_combo_zl_activation_adx",
            "ev_combo_bottom_div_rsi_bb",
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
    # ZLCC (主力持仓) Primitives - 状态转移专用
    # ================================================================

    def _build_zlcc_primitives(self, df: pl.DataFrame) -> pl.DataFrame:
        avail = set(df.columns)
        zl_cols = [c for c in ["zl1", "zl2", "zl3", "zl6", "zl12"] if c in avail]

        if len(zl_cols) < 2:
            return df

        # === Step 1: 先添加基础列 ===
        base_exprs = []

        # 1.1 上穿0状态
        cross_up_cols = []
        for zl in zl_cols:
            prev = pl.col(zl).shift(1).over("symbol")
            curr = pl.col(zl)
            col_name = f"_zl_{zl}_cross_up"
            cross_up_cols.append(col_name)
            base_exprs.append(
                ((prev < 0) & (curr >= 0)).cast(pl.Int8).alias(col_name)
            )

        # 1.2 收敛状态 - 先添加spread和mean
        zl_list = pl.concat_list([pl.col(c) for c in zl_cols])
        base_exprs.append(zl_list.list.std().alias("_zl_spread"))
        base_exprs.append(zl_list.list.mean().alias("_zl_mean"))

        df = df.with_columns(base_exprs)

        # === Step 2: 添加第一波派生列 ===
        stage2_exprs = []

        # 2.1 上穿0的数量
        cross_up_sum = sum(pl.col(c) for c in cross_up_cols)
        stage2_exprs.append(cross_up_sum.alias("_zl_cross_count"))

        # 2.2 前一期的spread（用于判断是否在收敛）
        stage2_exprs.append(
            pl.col("_zl_spread").shift(1).over("symbol").alias("_zl_spread_prev")
        )

        df = df.with_columns(stage2_exprs)

        # === Step 3: 添加第二波派生列 ===
        stage3_exprs = []

        # 3.1 是否在收敛：spread减小 且 mean上升
        stage3_exprs.append(
            (
                (pl.col("_zl_spread") < pl.col("_zl_spread_prev"))
                & (pl.col("_zl_mean") > pl.col("_zl_mean").shift(1).over("symbol"))
            ).cast(pl.Int8).alias("_zl_converging")
        )

        # 3.2 所有zl都为正
        all_pos = pl.lit(True)
        for zl in zl_cols:
            all_pos = all_pos & (pl.col(zl) > 0)
        stage3_exprs.append(all_pos.cast(pl.Int8).alias("_zl_all_positive"))

        # 3.3 zl方向一致向上：mean>0 且 spread较小
        stage3_exprs.append(
            (
                (pl.col("_zl_mean") > 0)
                & (pl.col("_zl_spread") < pl.col("_zl_mean").abs() * 0.5)
            ).cast(pl.Int8).alias("_zl_consensus_up")
        )

        # === Step 4: 添加solo breakout辅助列 ===
        stage4_exprs = []

        # zl3/zl6短期变化（5日、10日、15日）
        if "zl3" in zl_cols:
            stage4_exprs.append(
                (pl.col("zl3") - pl.col("zl3").shift(5).over("symbol")).alias("_zl3_chg5")
            )
            stage4_exprs.append(
                (pl.col("zl3") - pl.col("zl3").shift(10).over("symbol")).alias("_zl3_chg10")
            )
            stage4_exprs.append(
                (pl.col("zl3") - pl.col("zl3").shift(15).over("symbol")).alias("_zl3_chg15")
            )

        if "zl6" in zl_cols:
            stage4_exprs.append(
                (pl.col("zl6") - pl.col("zl6").shift(5).over("symbol")).alias("_zl6_chg5")
            )
            stage4_exprs.append(
                (pl.col("zl6") - pl.col("zl6").shift(10).over("symbol")).alias("_zl6_chg10")
            )
            stage4_exprs.append(
                (pl.col("zl6") - pl.col("zl6").shift(15).over("symbol")).alias("_zl6_chg15")
            )

        # 其他zl的稳定程度（zl1, zl2, zl12的变化量）
        other_zl = [c for c in zl_cols if c not in ["zl3", "zl6"]]
        if other_zl:
            # 最大变化量
            max_other_chg = pl.concat_list([
                (pl.col(c) - pl.col(c).shift(10).over("symbol")).abs() for c in other_zl
            ]).list.max()
            stage4_exprs.append(max_other_chg.alias("_zl_other_max_chg10"))

        # 未来qd突破信号（5-30天后）
        if "qd" in avail:
            stage4_exprs.append(
                pl.col("qd").shift(-5).over("symbol").alias("_qd_future5")
            )
            stage4_exprs.append(
                pl.col("qd").shift(-10).over("symbol").alias("_qd_future10")
            )
            stage4_exprs.append(
                pl.col("qd").shift(-15).over("symbol").alias("_qd_future15")
            )
            stage4_exprs.append(
                pl.col("qd").shift(-20).over("symbol").alias("_qd_future20")
            )
            stage4_exprs.append(
                pl.col("qd").shift(-30).over("symbol").alias("_qd_future30")
            )

        if stage4_exprs:
            df = df.with_columns(stage4_exprs)

        return df

    # ================================================================
    # ZLCC Events (主力资金行为事件) - 状态转移专用
    # 核心设计：
    #   1. 上穿0事件：zl从负变正
    #   2. 收敛事件：zl从离散变收敛
    #   3. 组合事件：上穿0 + 收敛
    # ================================================================

    def _build_zlcc_events(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)

        # === 事件1: 单个zl上穿0 ===
        if "_zl_cross_count" in avail:
            # 单个上穿
            exprs.append(
                (pl.col("_zl_cross_count") == 1).cast(pl.Int8).alias("ev_zl_cross_up_single")
            )
            # 多个上穿（>=2组）
            exprs.append(
                (pl.col("_zl_cross_count") >= 2).cast(pl.Int8).alias("ev_zl_cross_up_multi")
            )

        # === 事件2: 收敛状态 ===
        if "_zl_converging" in avail:
            # zl开始收敛（离散->紧密，方向变一致）
            exprs.append(pl.col("_zl_converging").cast(pl.Int8).alias("ev_zl_converging"))

        # === 事件3: 一致向上 ===
        if "_zl_consensus_up" in avail:
            exprs.append(pl.col("_zl_consensus_up").cast(pl.Int8).alias("ev_zl_consensus_up"))

        # === 事件4: 组合事件 ===
        # 上穿0 + 收敛（最强信号）
        if "_zl_cross_count" in avail and "_zl_converging" in avail:
            exprs.append(
                (
                    (pl.col("_zl_cross_count") >= 1)
                    & (pl.col("_zl_converging") == 1)
                ).cast(pl.Int8).alias("ev_zl_cross_converging")
            )

        # 上穿0 + 一致向上
        if "_zl_cross_count" in avail and "_zl_consensus_up" in avail:
            exprs.append(
                (
                    (pl.col("_zl_cross_count") >= 1)
                    & (pl.col("_zl_consensus_up") == 1)
                ).cast(pl.Int8).alias("ev_zl_cross_consensus")
            )

        # 全部zl正 + 收敛（牛市信号）
        if "_zl_all_positive" in avail and "_zl_converging" in avail:
            exprs.append(
                (
                    (pl.col("_zl_all_positive") == 1)
                    & (pl.col("_zl_converging") == 1)
                ).cast(pl.Int8).alias("ev_zl_bullish_regime")
            )

        # 收敛开始 -> 潜在启动
        if "_zl_converging" in avail and "_zl_consensus_up" in avail:
            # 收敛且即将形成共识
            exprs.append(
                (
                    (pl.col("_zl_converging") == 1)
                    | (pl.col("_zl_consensus_up") == 1)
                ).cast(pl.Int8).alias("ev_zl_activation")
            )

        # === 事件5: Solo Breakout (主力单独吸筹) ===
        # zl3/zl6短期大幅上涨 + 其他zl稳定 + 未来qd突破
        self._add_solo_breakout_events(exprs, avail)

        if exprs:
            df = df.with_columns(exprs)
        return df

    def _add_solo_breakout_events(self, exprs: List, avail: set) -> None:
        """添加主力单独吸筹事件
        逻辑：zl3或zl6短期大幅上涨，而其他zl稳定
              5-30天后qd从低位突破25-30
        """
        # 检查必要列
        has_zl3 = "_zl3_chg10" in avail
        has_zl6 = "_zl6_chg10" in avail
        has_other = "_zl_other_max_chg10" in avail
        has_future_qd = "_qd_future5" in avail

        if not (has_zl3 or has_zl6):
            return

        # 主力吸筹信号：zl3或zl6上涨，其他zl稳定
        solo_breakout = pl.lit(False)

        if has_zl3 and has_zl6 and has_other:
            # zl3大幅上涨 + 其他稳定
            zl3_surge = (
                (pl.col("_zl3_chg5") > 8) |
                (pl.col("_zl3_chg10") > 12) |
                (pl.col("_zl3_chg15") > 15)
            )
            zl3_solo = zl3_surge & (pl.col("_zl_other_max_chg10") < 5)

            # zl6大幅上涨 + 其他稳定
            zl6_surge = (
                (pl.col("_zl6_chg5") > 8) |
                (pl.col("_zl6_chg10") > 12) |
                (pl.col("_zl6_chg15") > 15)
            )
            zl6_solo = zl6_surge & (pl.col("_zl_other_max_chg10") < 5)

            solo_breakout = zl3_solo | zl6_solo
        elif has_zl3 and has_other:
            zl3_surge = (
                (pl.col("_zl3_chg5") > 8) |
                (pl.col("_zl3_chg10") > 12) |
                (pl.col("_zl3_chg15") > 15)
            )
            solo_breakout = zl3_surge & (pl.col("_zl_other_max_chg10") < 5)
        elif has_zl6 and has_other:
            zl6_surge = (
                (pl.col("_zl6_chg5") > 8) |
                (pl.col("_zl6_chg10") > 12) |
                (pl.col("_zl6_chg15") > 15)
            )
            solo_breakout = zl6_surge & (pl.col("_zl_other_max_chg10") < 5)
        else:
            # 没有足够的数据生成此事件
            return

        # qd从低位突破25-30（未来5-30天）
        if has_future_qd:
            qd_breakout_future = (
                ((pl.col("_qd_future5") >= 25) & (pl.col("qd") < 20)) |
                ((pl.col("_qd_future10") >= 25) & (pl.col("qd") < 20)) |
                ((pl.col("_qd_future15") >= 25) & (pl.col("qd") < 20)) |
                ((pl.col("_qd_future20") >= 25) & (pl.col("qd") < 20)) |
                ((pl.col("_qd_future30") >= 25) & (pl.col("qd") < 20)) |
                ((pl.col("_qd_future5") >= 30) & (pl.col("qd") < 25)) |
                ((pl.col("_qd_future10") >= 30) & (pl.col("qd") < 25)) |
                ((pl.col("_qd_future15") >= 30) & (pl.col("qd") < 25)) |
                ((pl.col("_qd_future20") >= 30) & (pl.col("qd") < 25)) |
                ((pl.col("_qd_future30") >= 30) & (pl.col("qd") < 25))
            )

            # 最终信号：主力吸筹 + qd突破
            exprs.append(
                (solo_breakout & qd_breakout_future).cast(pl.Int8).alias("ev_zl_solo_breakout")
            )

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
    # Combo Events (多因子共振组合事件) - 使用新的ZLCC状态转移事件
    # ================================================================

    def _build_combo_events(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        avail = set(df.columns)

        has_zl_cross = "ev_zl_cross_up_single" in avail or "ev_zl_cross_up_multi" in avail
        has_zl_converging = "ev_zl_converging" in avail
        has_zl_consensus = "ev_zl_consensus_up" in avail
        has_zl_activation = "ev_zl_activation" in avail
        has_bottom_div = "ev_dxqr_bottom_diverge" in avail
        has_rsi = "rsi1" in avail
        has_bb = "bb" in avail
        has_adx = "adx" in avail

        # === ZLCC + DXQR 组合事件 ===
        # 上穿0 + 底部背离（共振做多信号）
        if has_zl_cross and has_bottom_div:
            exprs.append(
                (
                    (pl.col("ev_zl_cross_up_single") == 1)
                    & (pl.col("ev_dxqr_bottom_diverge") == 1)
                ).cast(pl.Int8).alias("ev_combo_zl_cross_diverge")
            )

        # 收敛 + 底部背离
        if has_zl_converging and has_bottom_div:
            exprs.append(
                (
                    (pl.col("ev_zl_converging") == 1)
                    & (pl.col("ev_dxqr_bottom_diverge") == 1)
                ).cast(pl.Int8).alias("ev_combo_zl_converge_diverge")
            )

        # === ZLCC + 技术指标组合事件 ===
        # 上穿0 + RSI超卖
        if has_zl_cross and has_rsi:
            exprs.append(
                (
                    (pl.col("ev_zl_cross_up_multi") == 1)
                    & (pl.col("rsi1") < 35)
                ).cast(pl.Int8).alias("ev_combo_zl_cross_rsi_oversold")
            )

        # 收敛 + RSI超卖
        if has_zl_converging and has_rsi:
            exprs.append(
                (
                    (pl.col("ev_zl_converging") == 1)
                    & (pl.col("rsi1") < 35)
                ).cast(pl.Int8).alias("ev_combo_zl_converge_rsi")
            )

        # 共识形成 + BOLL收口
        if has_zl_consensus and has_bb:
            exprs.append(
                (
                    (pl.col("ev_zl_consensus_up") == 1)
                    & (pl.col("bb") < 0.4)
                ).cast(pl.Int8).alias("ev_combo_zl_consensus_boll")
            )

        # 潜在启动 + ADX走强
        if has_zl_activation and has_adx:
            exprs.append(
                (
                    (pl.col("ev_zl_activation") == 1)
                    & (pl.col("adx") > 25)
                ).cast(pl.Int8).alias("ev_combo_zl_activation_adx")
            )

        # === 保留有用的旧事件 ===
        # 底部背离 + RSI + BOLL
        if has_bottom_div and has_rsi and has_bb:
            exprs.append(
                (
                    (pl.col("ev_dxqr_bottom_diverge") == 1)
                    & (pl.col("rsi1") < 30)
                    & (pl.col("bb") < 0.2)
                ).cast(pl.Int8).alias("ev_combo_bottom_div_rsi_bb")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df
