"""
Intraday State Machine — V2核心模块
维护日内状态机，将min60因子序列转化为日内状态摘要。

流程: min60 bar → state.update() → 日末状态摘要 → 日线上下文特征
"""
import polars as pl
import numpy as np
from typing import List, Dict
from core.logger import Logger

logger = Logger.get_logger("intraday_state_machine", "trainhub")


class IntradayStateMachine:
    """
    日内状态机：跟踪每只股票的日内趋势/波动率/资金流/突破/风险状态。
    每日重置，日末输出状态摘要。
    """

    def generate(self, min60_df: pl.DataFrame) -> pl.DataFrame:
        """
        输入: min60 CS数据 (symbol, date/datetime, 因子列...)
        输出: 日线状态摘要 (symbol, date, st60_* 状态列)
        """
        df = min60_df.clone()

        if "datetime" in df.columns and "date" not in df.columns:
            df = df.with_columns(pl.col("datetime").dt.date().cast(pl.Date).alias("date"))

        df = df.sort(["symbol", "date", "datetime"])

        # 计算bar级状态指标
        df = self._compute_bar_states(df)

        # 按日聚合状态
        daily_states = self._aggregate_states(df)

        # 生成衍生状态特征
        daily_states = self._derive_state_features(daily_states)

        st_cols = [c for c in daily_states.columns if c.startswith("st60_")]
        logger.info(f"Generated {len(st_cols)} intraday state features")
        return daily_states

    def _compute_bar_states(self, df: pl.DataFrame) -> pl.DataFrame:
        """计算每根K线的状态指标。"""
        exprs = []

        # --- Trend State ---
        if all(c in df.columns for c in ["close", "open"]):
            exprs.append(
                (pl.col("close") > pl.col("open")).cast(pl.Int8).alias("_bar_bullish")
            )
            exprs.append(
                ((pl.col("close") - pl.col("open")) / (pl.col("open") + 1e-10)).alias("_bar_return")
            )

        if "dif" in df.columns:
            exprs.append(
                (pl.col("dif") > 0).cast(pl.Int8).alias("_dif_positive")
            )

        # --- Volatility State ---
        if all(c in df.columns for c in ["high", "low"]):
            exprs.append(
                ((pl.col("high") - pl.col("low")) / (pl.col("low") + 1e-10)).alias("_bar_range")
            )

        if "band_width" in df.columns:
            exprs.append(pl.col("band_width").alias("_bw"))

        # --- Flow State ---
        if "vol" in df.columns:
            exprs.append(pl.col("vol").alias("_vol"))

        if "amount" in df.columns:
            exprs.append(pl.col("amount").alias("_amount"))

        # --- Momentum State ---
        if "adx" in df.columns:
            exprs.append(pl.col("adx").alias("_adx"))

        if "rsi1" in df.columns:
            exprs.append(pl.col("rsi1").alias("_rsi"))

        if "cci" in df.columns:
            exprs.append(pl.col("cci").alias("_cci"))

        df = df.with_columns(exprs)
        return df

    def _aggregate_states(self, df: pl.DataFrame) -> pl.DataFrame:
        """按日聚合bar级状态。"""
        agg_exprs = []

        # --- Trend State Aggregation ---
        if "_bar_bullish" in df.columns:
            agg_exprs.extend([
                pl.col("_bar_bullish").sum().alias("st60_bullish_bars"),
                pl.col("_bar_bullish").mean().alias("st60_bullish_ratio"),
            ])

        if "_bar_return" in df.columns:
            agg_exprs.extend([
                pl.col("_bar_return").sum().alias("st60_intraday_return"),
                pl.col("_bar_return").mean().alias("st60_avg_bar_return"),
                pl.col("_bar_return").std().alias("st60_return_volatility"),
            ])

        if "_dif_positive" in df.columns:
            agg_exprs.append(
                pl.col("_dif_positive").mean().alias("st60_dif_positive_ratio")
            )

        # --- Volatility State Aggregation ---
        if "_bar_range" in df.columns:
            agg_exprs.extend([
                pl.col("_bar_range").mean().alias("st60_avg_bar_range"),
                pl.col("_bar_range").max().alias("st60_max_bar_range"),
                pl.col("_bar_range").std().alias("st60_range_volatility"),
            ])

        if "_bw" in df.columns:
            agg_exprs.extend([
                pl.col("_bw").mean().alias("st60_bw_mean"),
                pl.col("_bw").last().alias("st60_bw_last"),
                (pl.col("_bw").last() - pl.col("_bw").first()).alias("st60_bw_delta"),
            ])

        # --- Flow State Aggregation ---
        if "_vol" in df.columns:
            agg_exprs.extend([
                pl.col("_vol").sum().alias("st60_vol_total"),
                pl.col("_vol").mean().alias("st60_vol_avg"),
                pl.col("_vol").std().alias("st60_vol_std"),
                (pl.col("_vol").last() / (pl.col("_vol").mean() + 1e-10)).alias("st60_vol_close_strength"),
            ])

        if "_amount" in df.columns:
            agg_exprs.extend([
                pl.col("_amount").sum().alias("st60_amount_total"),
                (pl.col("_amount").last() / (pl.col("_amount").mean() + 1e-10)).alias("st60_amount_close_strength"),
            ])

        # --- Momentum State Aggregation ---
        if "_adx" in df.columns:
            agg_exprs.extend([
                pl.col("_adx").mean().alias("st60_adx_mean"),
                pl.col("_adx").last().alias("st60_adx_last"),
            ])

        if "_rsi" in df.columns:
            agg_exprs.extend([
                pl.col("_rsi").mean().alias("st60_rsi_mean"),
                pl.col("_rsi").last().alias("st60_rsi_last"),
                (pl.col("_rsi").last() - pl.col("_rsi").first()).alias("st60_rsi_delta"),
            ])

        if "_cci" in df.columns:
            agg_exprs.extend([
                pl.col("_cci").mean().alias("st60_cci_mean"),
                pl.col("_cci").last().alias("st60_cci_last"),
            ])

        # --- Bar count ---
        agg_exprs.append(pl.len().alias("st60_n_bars"))

        if not agg_exprs:
            return df.group_by(["symbol", "date"]).agg(pl.len().alias("st60_n_bars"))

        result = df.group_by(["symbol", "date"]).agg(agg_exprs)
        return result

    def _derive_state_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """从聚合状态生成衍生特征。"""
        exprs = []

        # 趋势强度: 阳线比例 * 日内收益方向
        if "st60_bullish_ratio" in df.columns and "st60_intraday_return" in df.columns:
            exprs.append(
                (pl.col("st60_bullish_ratio") * pl.when(pl.col("st60_intraday_return") > 0).then(1).otherwise(-1))
                .alias("st60_trend_strength")
            )

        # 波动率状态: 高/低
        if "st60_avg_bar_range" in df.columns:
            exprs.append(
                pl.when(pl.col("st60_avg_bar_range") > pl.col("st60_avg_bar_range").median() * 1.5)
                .then(pl.lit(2))  # high_vol
                .when(pl.col("st60_avg_bar_range") < pl.col("st60_avg_bar_range").median() * 0.5)
                .then(pl.lit(0))  # low_vol
                .otherwise(pl.lit(1))  # normal_vol
                .alias("st60_volatility_regime")
                .cast(pl.Int8)
            )

        # 资金流状态: 尾盘放量/缩量
        if "st60_vol_close_strength" in df.columns:
            exprs.append(
                pl.when(pl.col("st60_vol_close_strength") > 1.5)
                .then(pl.lit(2))  # late_surge
                .when(pl.col("st60_vol_close_strength") < 0.5)
                .then(pl.lit(0))  # late_dry
                .otherwise(pl.lit(1))  # normal
                .alias("st60_flow_regime")
                .cast(pl.Int8)
            )

        # 趋势状态: ADX-based
        if "st60_adx_mean" in df.columns:
            exprs.append(
                pl.when(pl.col("st60_adx_mean") > 30)
                .then(pl.lit(2))  # strong_trend
                .when(pl.col("st60_adx_mean") > 20)
                .then(pl.lit(1))  # moderate_trend
                .otherwise(pl.lit(0))  # no_trend
                .alias("st60_trend_regime")
                .cast(pl.Int8)
            )

        # RSI状态
        if "st60_rsi_last" in df.columns:
            exprs.append(
                pl.when(pl.col("st60_rsi_last") > 70)
                .then(pl.lit(2))  # overbought
                .when(pl.col("st60_rsi_last") < 30)
                .then(pl.lit(0))  # oversold
                .otherwise(pl.lit(1))  # neutral
                .alias("st60_rsi_regime")
                .cast(pl.Int8)
            )

        # 风险分数: 综合指标
        risk_components = []
        if "st60_return_volatility" in df.columns:
            risk_components.append(pl.col("st60_return_volatility").clip(0, 0.1) / 0.1)
        if "st60_max_bar_range" in df.columns:
            risk_components.append(pl.col("st60_max_bar_range").clip(0, 0.1) / 0.1)
        if "st60_vol_std" in df.columns and "st60_vol_avg" in df.columns:
            risk_components.append((pl.col("st60_vol_std") / (pl.col("st60_vol_avg") + 1e-10)).clip(0, 3) / 3)

        if risk_components:
            combined = risk_components[0]
            for rc in risk_components[1:]:
                combined = combined + rc
            exprs.append(
                (combined / len(risk_components)).alias("st60_risk_score")
            )

        if exprs:
            df = df.with_columns(exprs)
        return df

    def get_state_columns(self) -> List[str]:
        return [
            "st60_bullish_bars", "st60_bullish_ratio",
            "st60_intraday_return", "st60_avg_bar_return", "st60_return_volatility",
            "st60_dif_positive_ratio",
            "st60_avg_bar_range", "st60_max_bar_range", "st60_range_volatility",
            "st60_bw_mean", "st60_bw_last", "st60_bw_delta",
            "st60_vol_total", "st60_vol_avg", "st60_vol_std", "st60_vol_close_strength",
            "st60_amount_total", "st60_amount_close_strength",
            "st60_adx_mean", "st60_adx_last",
            "st60_rsi_mean", "st60_rsi_last", "st60_rsi_delta",
            "st60_cci_mean", "st60_cci_last",
            "st60_n_bars",
            "st60_trend_strength", "st60_volatility_regime",
            "st60_flow_regime", "st60_trend_regime",
            "st60_rsi_regime", "st60_risk_score",
        ]
