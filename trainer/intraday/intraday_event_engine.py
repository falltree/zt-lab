"""
Intraday Event Engine — V2核心模块
将min60因子转化为日内事件状态，再聚合成日线上下文特征。

流程: min60 factor → bar event detector → event aggregation → daily event summary
"""
import polars as pl
import numpy as np
from typing import List, Dict
from core.logger import Logger

logger = Logger.get_logger("intraday_event_engine", "trainhub")


class IntradayEventEngine:
    """日内事件引擎：从min60因子序列检测日内事件，生成日线事件摘要。"""

    def generate(self, min60_df: pl.DataFrame) -> pl.DataFrame:
        """
        输入: min60 CS数据 (symbol, date/datetime, 因子列...)
        输出: 日线事件摘要 (symbol, date, ev60_* 事件列)
        """
        df = min60_df.clone()

        # 确保有date列
        if "datetime" in df.columns and "date" not in df.columns:
            df = df.with_columns(pl.col("datetime").dt.date().cast(pl.Date).alias("date"))

        df = df.sort(["symbol", "date", "datetime"])

        # Step 1: 检测bar级事件
        df = self._detect_bar_events(df)

        # Step 2: 按日聚合事件
        daily_events = self._aggregate_to_daily(df)

        ev_cols = [c for c in daily_events.columns if c.startswith("ev60_")]
        logger.info(f"Generated {len(ev_cols)} intraday event features")
        return daily_events

    def _detect_bar_events(self, df: pl.DataFrame) -> pl.DataFrame:
        """检测每根K线上的事件标记。"""
        exprs = []

        # --- Trend Events ---
        if all(c in df.columns for c in ["dif", "dea"]):
            exprs.append(
                (pl.col("dif") > pl.col("dea")).cast(pl.Int8).alias("_macd_golden")
            )
            exprs.append(
                (pl.col("dif") < pl.col("dea")).cast(pl.Int8).alias("_macd_death")
            )
            exprs.append(
                (pl.col("dif") - pl.col("dea")).alias("_macd_hist")
            )

        if all(c in df.columns for c in ["k", "d"]):
            exprs.append(
                (pl.col("k") > pl.col("d")).cast(pl.Int8).alias("_kd_golden")
            )
            exprs.append(
                (pl.col("k") < pl.col("d")).cast(pl.Int8).alias("_kd_death")
            )

        if all(c in df.columns for c in ["pdi", "mdi"]):
            exprs.append(
                (pl.col("pdi") > pl.col("mdi")).cast(pl.Int8).alias("_dmi_bullish")
            )

        # --- Volatility Events ---
        if "bb" in df.columns:
            # bb > 0 表示价格在布林带上方
            exprs.append(
                (pl.col("bb") > 1.0).cast(pl.Int8).alias("_above_upper_band")
            )
            exprs.append(
                (pl.col("bb") < 0.0).cast(pl.Int8).alias("_below_lower_band")
            )

        if "band_width" in df.columns:
            exprs.append(
                pl.col("band_width").alias("_bw_raw")
            )

        if "cci" in df.columns:
            exprs.append(
                (pl.col("cci") > 100).cast(pl.Int8).alias("_cci_overbought")
            )
            exprs.append(
                (pl.col("cci") < -100).cast(pl.Int8).alias("_cci_oversold")
            )

        # --- Flow Events ---
        if "vol" in df.columns:
            exprs.append(pl.col("vol").alias("_vol_raw"))
            # 日内成交量相对强度（需在group_by中计算）
            exprs.append(
                (pl.col("vol") > pl.col("vol").rolling_mean(4).over("symbol", "date")).cast(pl.Int8).alias("_vol_surge")
            )

        if "adx" in df.columns:
            exprs.append(
                (pl.col("adx") > 25).cast(pl.Int8).alias("_strong_trend_bar")
            )
            exprs.append(
                (pl.col("adx") < 20).cast(pl.Int8).alias("_weak_trend_bar")
            )

        # --- RSI Events ---
        if "rsi1" in df.columns:
            exprs.append(
                (pl.col("rsi1") > 70).cast(pl.Int8).alias("_rsi_overbought")
            )
            exprs.append(
                (pl.col("rsi1") < 30).cast(pl.Int8).alias("_rsi_oversold")
            )

        df = df.with_columns(exprs)
        return df

    def _aggregate_to_daily(self, df: pl.DataFrame) -> pl.DataFrame:
        """将bar级事件聚合为日线事件摘要。"""
        agg_exprs = []

        # 基础聚合键
        group_keys = ["symbol", "date"]

        # --- Trend Aggregation ---
        if "_macd_golden" in df.columns:
            agg_exprs.extend([
                pl.col("_macd_golden").sum().alias("ev60_macd_golden_count"),
                pl.col("_macd_death").sum().alias("ev60_macd_death_count"),
            ])

        if "_macd_hist" in df.columns:
            agg_exprs.extend([
                pl.col("_macd_hist").last().alias("ev60_macd_hist_last"),
                pl.col("_macd_hist").mean().alias("ev60_macd_hist_mean"),
                (pl.col("_macd_hist").last() - pl.col("_macd_hist").first()).alias("ev60_macd_hist_trend"),
            ])

        if "_kd_golden" in df.columns:
            agg_exprs.extend([
                pl.col("_kd_golden").sum().alias("ev60_kd_golden_count"),
                pl.col("_kd_death").sum().alias("ev60_kd_death_count"),
            ])

        if "_dmi_bullish" in df.columns:
            agg_exprs.append(
                pl.col("_dmi_bullish").sum().alias("ev60_dmi_bullish_bars")
            )

        # --- Volatility Aggregation ---
        if "_above_upper_band" in df.columns:
            agg_exprs.extend([
                pl.col("_above_upper_band").sum().alias("ev60_above_upper_band_count"),
                pl.col("_below_lower_band").sum().alias("ev60_below_lower_band_count"),
            ])

        if "_bw_raw" in df.columns:
            agg_exprs.extend([
                pl.col("_bw_raw").mean().alias("ev60_bw_mean"),
                pl.col("_bw_raw").last().alias("ev60_bw_last"),
                (pl.col("_bw_raw").last() - pl.col("_bw_raw").first()).alias("ev60_bw_trend"),
            ])

        if "_cci_overbought" in df.columns:
            agg_exprs.extend([
                pl.col("_cci_overbought").sum().alias("ev60_cci_overbought_bars"),
                pl.col("_cci_oversold").sum().alias("ev60_cci_oversold_bars"),
            ])

        # --- Flow Aggregation ---
        if "_vol_raw" in df.columns:
            agg_exprs.extend([
                pl.col("_vol_raw").sum().alias("ev60_vol_total"),
                pl.col("_vol_raw").last().alias("ev60_vol_last"),
                pl.col("_vol_raw").std().alias("ev60_vol_std"),
            ])

        if "_vol_surge" in df.columns:
            agg_exprs.append(
                pl.col("_vol_surge").sum().alias("ev60_vol_surge_count")
            )

        # --- Trend Strength Aggregation ---
        if "_strong_trend_bar" in df.columns:
            agg_exprs.extend([
                pl.col("_strong_trend_bar").sum().alias("ev60_strong_trend_bars"),
                pl.col("_weak_trend_bar").sum().alias("ev60_weak_trend_bars"),
            ])

        # --- RSI Aggregation ---
        if "_rsi_overbought" in df.columns:
            agg_exprs.extend([
                pl.col("_rsi_overbought").sum().alias("ev60_rsi_overbought_bars"),
                pl.col("_rsi_oversold").sum().alias("ev60_rsi_oversold_bars"),
            ])

        # --- Bar count ---
        agg_exprs.append(pl.len().alias("ev60_n_bars"))

        if not agg_exprs:
            logger.warning("No bar events detected, returning empty aggregation")
            return df.group_by(group_keys).agg(pl.len().alias("ev60_n_bars"))

        result = df.group_by(group_keys).agg(agg_exprs)
        return result

    def get_event_columns(self) -> List[str]:
        return [
            "ev60_macd_golden_count", "ev60_macd_death_count",
            "ev60_macd_hist_last", "ev60_macd_hist_mean", "ev60_macd_hist_trend",
            "ev60_kd_golden_count", "ev60_kd_death_count",
            "ev60_dmi_bullish_bars",
            "ev60_above_upper_band_count", "ev60_below_lower_band_count",
            "ev60_bw_mean", "ev60_bw_last", "ev60_bw_trend",
            "ev60_cci_overbought_bars", "ev60_cci_oversold_bars",
            "ev60_vol_total", "ev60_vol_last", "ev60_vol_std",
            "ev60_vol_surge_count",
            "ev60_strong_trend_bars", "ev60_weak_trend_bars",
            "ev60_rsi_overbought_bars", "ev60_rsi_oversold_bars",
            "ev60_n_bars",
        ]
