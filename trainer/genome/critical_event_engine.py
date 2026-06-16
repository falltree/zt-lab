"""
Critical Event Engine - ACOS 3.0
Layer 3 临界事件检测: 系统从稳定态向不稳定态转换的早期信号

核心原则: 检测SETUP而非BREAKOUT
  - 确认事件(Confirmation): "已经发生了什么" → 滞后于价格
  - 临界事件(Critical): "即将发生什么" → 领先于价格

四类临界事件 (全部 redesigned 为 LEADING 信号):

  1. Compression Setup    - 压缩蓄能 (BB仍在收缩+量不缩+价靠MA, 突破前的储能状态)
  2. Drift Deceleration   - 动量减速 (因子仍在下降但减速, 反转前的刹车信号)
  3. Divergence Building  - 背离形成 (价格接近前低但因子已高于前低, 背离正在构建中)
  4. Critical Sync        - 临界同步 (多因子同时进入临界setup, 最强领先信号)

关键区别于旧版:
  - 旧版drift_from_oversold: RSI<30且回升 → 已经反弹了(确认)
  - 新版drift_decel_oversold: RSI<30且下降减速 → 还没反弹但快要了(临界)
  - 旧版compression: BB收缩 → 已经在收缩了(状态)
  - 新版compression_setup: BB收缩+量不缩+价靠MA+ADX低 → 蓄能完毕待突破(临界)
  - 旧版divergence: 价格已创新低+因子更高 → 已经背离了(确认)
  - 新版divergence_building: 价格接近前低+因子已更高 → 背离正在形成(临界)

输入: CS因子数据 (symbol, date, close, ...33因子列)
输出: [date, code, event_type, event_name, intensity]
"""
from __future__ import annotations

from typing import Dict, List, Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("critical_event_engine", "trainhub")

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

_EVENT_SCHEMA: Dict[str, pl.DataType] = {
    "date": pl.Date,
    "code": pl.Utf8,
    "event_type": pl.Utf8,
    "event_name": pl.Utf8,
    "intensity": pl.Float32,
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Rolling window for percentile / range normalization
_RANGE_WINDOW: int = 120

# Factors with extreme zones for deceleration detection
_EXTREME_FACTORS: Dict[str, Dict[str, float]] = {
    # factor: {"low": oversold_threshold, "high": overbought_threshold}
    "rsi1": {"low": 35, "high": 65},
    "rsi2": {"low": 35, "high": 65},
    "rsi3": {"low": 35, "high": 65},
    "k":    {"low": 25, "high": 75},
    "d":    {"low": 25, "high": 75},
    "cci":  {"low": -100, "high": 100},
    "adtm": {"low": -0.5, "high": 0.5},
}

# Factors for divergence building detection
_DIV_FACTORS: List[str] = ["rsi1", "rsi2", "cci", "macd", "dif", "jqd", "k"]


class CriticalEventEngine:
    """ACOS 3.0 Critical Event Engine

    检测系统从稳定态向不稳定态转换的早期信号 (BEFORE price changes).
    所有事件都是 LEADING 信号, 不是 CONFIRMATION 信号.
    """

    # ==================================================================
    # Public API
    # ==================================================================

    @staticmethod
    def compute_events(cs_df: pl.DataFrame) -> pl.DataFrame:
        """Compute critical events from CS factor data.

        Args:
            cs_df: DataFrame with columns [symbol, date, close, ...factor_columns]

        Returns:
            DataFrame with schema [date, code, event_type, event_name, intensity]
        """
        logger.info(f"Computing critical events from {len(cs_df):,} rows")

        if cs_df.is_empty():
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        df = cs_df.sort(["symbol", "date"])

        fragments: List[pl.DataFrame] = []

        # 1. Compression Setup (压缩蓄能, 突破前的储能状态)
        comp = CriticalEventEngine._compute_compression_setup(df)
        if not comp.is_empty():
            fragments.append(comp)

        # 2. Drift Deceleration (动量减速, 反转前的刹车信号)
        decel = CriticalEventEngine._compute_drift_deceleration(df)
        if not decel.is_empty():
            fragments.append(decel)

        # 3. Divergence Building (背离正在形成, 价格接近前低但因子已更高)
        div = CriticalEventEngine._compute_divergence_building(df)
        if not div.is_empty():
            fragments.append(div)

        # 4. Critical Sync (多因子同时进入临界setup)
        sync = CriticalEventEngine._compute_critical_sync(df)
        if not sync.is_empty():
            fragments.append(sync)

        if not fragments:
            logger.info("No critical events detected")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        result = pl.concat(fragments, how="diagonal_relaxed").sort(
            ["date", "code", "event_name"]
        )
        result = result.filter(pl.col("intensity").is_not_null())
        logger.info(f"Produced {len(result):,} critical event rows")
        return result

    @staticmethod
    def save_events(events_df: pl.DataFrame) -> None:
        """Save events to parquet, partitioned by year/month."""
        if events_df.is_empty():
            logger.warning("No critical events to save")
            return

        df = events_df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ])

        for (year, month), group in df.group_by(["year", "month"]):
            y = year if isinstance(year, int) else int(year)
            m = month if isinstance(month, int) else int(month)
            out_path = PathGuard.get_events_path(
                "critical",
                f"year={y}/month={m:02d}/data.parquet",
            )
            PathGuard.ensure_dir(out_path.parent)
            PathGuard.write_parquet(
                group.drop(["year", "month"]),
                out_path,
                compression="zstd",
            )
            logger.info(f"Saved {len(group):,} critical events to {out_path}")

    @staticmethod
    def load_events(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pl.DataFrame:
        """Load events from parquet partitions."""
        base = PathGuard.get_events_path("critical")
        if not base.exists():
            logger.warning(f"Critical events path does not exist: {base}")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        parquet_files = sorted(base.glob("**/data.parquet"))
        if not parquet_files:
            logger.warning("No critical event parquet files found")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        if start_date or end_date:
            filtered = []
            for pf in parquet_files:
                parts = pf.parts
                y_val = m_val = None
                for i, p in enumerate(parts):
                    if p.startswith("year="):
                        y_val = int(p.split("=")[1])
                        m_val = int(parts[i + 1].split("=")[1].split("/")[0])
                        break
                if y_val is None:
                    filtered.append(pf)
                    continue
                if start_date:
                    sy = int(start_date[:4])
                    sm = int(start_date[5:7]) if len(start_date) > 7 else 1
                    if (y_val, m_val) < (sy, sm):
                        continue
                if end_date:
                    ey = int(end_date[:4])
                    em = int(end_date[5:7]) if len(end_date) > 7 else 12
                    if (y_val, m_val) > (ey, em):
                        continue
                filtered.append(pf)
            parquet_files = filtered

        if not parquet_files:
            logger.info("No critical event files in specified date range")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        dfs = [PathGuard.read_parquet(f) for f in parquet_files]
        result = pl.concat(dfs, how="diagonal_relaxed")

        if start_date:
            result = result.filter(
                pl.col("date") >= pl.lit(start_date).str.to_date()
            )
        if end_date:
            result = result.filter(
                pl.col("date") <= pl.lit(end_date).str.to_date()
            )

        logger.info(
            f"Loaded {len(result):,} critical events from "
            f"{len(parquet_files)} partitions"
        )
        return result

    @staticmethod
    def compute_events_incremental(last_date: Optional[str] = None) -> pl.DataFrame:
        """Incrementally compute events from CS data newer than last_date."""
        cs_base = PathGuard.get_cs_path("daily")
        if not cs_base.exists():
            logger.warning("CS daily path does not exist")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        parquet_files = sorted(cs_base.glob("**/data.parquet"))
        if not parquet_files:
            logger.warning("No CS daily parquet files found")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        if last_date:
            filtered = []
            for pf in parquet_files:
                parts = pf.parts
                for i, p in enumerate(parts):
                    if p.startswith("year="):
                        y_val = int(p.split("=")[1])
                        m_val = int(parts[i + 1].split("=")[1].split("/")[0])
                        break
                else:
                    continue
                sy = int(last_date[:4])
                sm = int(last_date[5:7]) if len(last_date) > 7 else 1
                if (y_val, m_val) >= (sy, sm):
                    filtered.append(pf)
            parquet_files = filtered

        if not parquet_files:
            logger.info("No new CS data to process for critical events")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        total_rows = 0
        for pf in parquet_files:
            cs_df = PathGuard.read_parquet(pf)

            if last_date:
                cs_df = cs_df.filter(
                    pl.col("date") > pl.lit(last_date).str.to_date()
                )

            if cs_df.is_empty():
                continue

            events_df = CriticalEventEngine.compute_events(cs_df)
            del cs_df

            if events_df.is_empty():
                continue

            CriticalEventEngine.save_events(events_df)
            total_rows += len(events_df)
            del events_df

        logger.info(
            f"Critical event incremental computation complete: "
            f"{total_rows:,} total events"
        )
        return pl.DataFrame(schema=_EVENT_SCHEMA)

    # ==================================================================
    # 1. Compression Setup (压缩蓄能)
    # ==================================================================

    @staticmethod
    def _compute_compression_setup(df: pl.DataFrame) -> pl.DataFrame:
        """检测压缩蓄能事件 — 突破前的储能状态

        关键: BB仍在收缩(未扩张), 能量蓄积中, 突破尚未发生

        条件 (全部满足):
        1. BB Width在120日底部20%分位 (极窄)
        2. BB Width仍在下降 (5日内下降天数>=3, 还在收缩)
        3. 成交量不萎缩 (vol/mavol5 > 0.8, 量在价先)
        4. 价格靠近均线 (|close - mb| / close < 0.02, 价格未偏离)
        5. ADX < 25 (趋势尚未形成)

        Intensity = (窄度 + 收缩度 + 量能维持 + 价格靠MA + 趋势弱) / 5
        """
        required = {"symbol", "date", "close", "band_width", "vol", "mavol5", "mb", "adx"}
        if not required.issubset(set(df.columns)):
            missing = required - set(df.columns)
            logger.debug(f"Compression setup: missing columns {missing}")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        bw_diff = pl.col("band_width").diff().over("symbol")

        df_comp = df.with_columns([
            # BB Width 120日20%分位
            pl.col("band_width")
            .rolling_quantile(quantile=0.20, window_size=_RANGE_WINDOW, min_periods=1)
            .over("symbol")
            .alias("_bw_p20"),
            # 5日内BB Width下降天数
            (bw_diff < 0).cast(pl.Int32).rolling_sum(5, min_periods=1).over("symbol").alias(
                "_bw_decline_count"
            ),
            # 成交量比率
            (pl.col("vol") / (pl.col("mavol5") + 1e-8)).alias("_vol_ratio"),
            # 价格偏离均线
            ((pl.col("close") - pl.col("mb")).abs() / (pl.col("close") + 1e-8)).alias(
                "_price_deviation"
            ),
            # BB Width滚动极值
            pl.col("band_width")
            .rolling_max(_RANGE_WINDOW, min_periods=1).over("symbol").alias("_bw_max120"),
            pl.col("band_width")
            .rolling_min(_RANGE_WINDOW, min_periods=1).over("symbol").alias("_bw_min120"),
            # BB Width 5日前值
            pl.col("band_width").shift(5).over("symbol").alias("_bw_5d_ago"),
        ])

        # 严格过滤: 5个条件全部满足
        compressed = df_comp.filter(
            (pl.col("band_width") < pl.col("_bw_p20"))       # 极窄
            & (pl.col("_bw_decline_count") >= 3)              # 仍在收缩
            & (pl.col("_vol_ratio") > 0.8)                    # 量不缩
            & (pl.col("_price_deviation") < 0.02)             # 价格靠MA
            & (pl.col("adx") < 25)                            # 趋势未形成
        )

        if compressed.is_empty():
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        result = compressed.with_columns([
            # 窄度: BB Width在历史范围中的位置 (越低越强)
            (
                1.0
                - (pl.col("band_width") - pl.col("_bw_min120"))
                / (pl.col("_bw_max120") - pl.col("_bw_min120") + 1e-8)
            ).clip(0.0, 1.0).alias("_narrowness"),
            # 收缩度: 5日内band_width下降比例
            (
                (pl.col("_bw_5d_ago") - pl.col("band_width"))
                / (pl.col("_bw_5d_ago") + 1e-8)
            ).clip(0.0, 1.0).alias("_contraction"),
            # 量能维持度
            ((pl.col("_vol_ratio").clip(0.8, 1.5) - 0.8) / 0.7).clip(0.0, 1.0).alias("_vol_maintain"),
            # 价格靠MA度
            (1.0 - pl.col("_price_deviation") / 0.02).clip(0.0, 1.0).alias("_price_near_ma"),
            # 趋势弱度 (ADX越低越强)
            (1.0 - pl.col("adx") / 25.0).clip(0.0, 1.0).alias("_trend_weakness"),
        ]).with_columns([
            # 综合强度: 5维度平均
            (
                (pl.col("_narrowness") + pl.col("_contraction")
                 + pl.col("_vol_maintain") + pl.col("_price_near_ma")
                 + pl.col("_trend_weakness")) / 5.0
            ).clip(0.0, 1.0).cast(pl.Float32).alias("intensity"),
        ]).select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.lit("critical", dtype=pl.Utf8).alias("event_type"),
            pl.lit("compression_setup", dtype=pl.Utf8).alias("event_name"),
            pl.col("intensity"),
        ])

        logger.debug(f"Compression setup events: {len(result):,}")
        return result

    # ==================================================================
    # 2. Drift Deceleration (动量减速)
    # ==================================================================

    @staticmethod
    def _compute_drift_deceleration(df: pl.DataFrame) -> pl.DataFrame:
        """检测动量减速事件 — 反转前的刹车信号

        关键: 因子仍在下降/上升, 但速度在减慢, 还未反转

        看涨减速 (Bull Deceleration):
          - 因子仍在极端低位 (低于阈值)
          - 因子仍在下降 (一阶导 < 0)
          - 但下降速度在减慢 (二阶导 > 0, 即加速度为正)
          - 这意味着: 还在跌, 但跌得越来越慢, 快要停了

        看跌减速 (Bear Deceleration):
          - 因子仍在极端高位 (高于阈值)
          - 因子仍在上升 (一阶导 > 0)
          - 但上升速度在减慢 (二阶导 < 0, 即加速度为负)
          - 这意味着: 还在涨, 但涨得越来越慢, 快要停了

        应用于: rsi1, rsi2, rsi3, k, d, cci, adtm

        Intensity = |加速度| / (因子值域 + 1e-8) × 极端程度
        """
        available = {f: t for f, t in _EXTREME_FACTORS.items() if f in df.columns}
        if not available:
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        exprs: List[pl.Expr] = []
        for factor, thresholds in available.items():
            delta = pl.col(factor).diff().over("symbol")
            delta_prev = delta.shift(1).over("symbol")
            accel = delta - delta_prev  # 二阶导数

            exprs.extend([
                delta.alias(f"_delta_{factor}"),
                delta_prev.alias(f"_delta_prev_{factor}"),
                accel.alias(f"_accel_{factor}"),
                # 因子值域
                (
                    pl.col(factor).rolling_max(_RANGE_WINDOW, min_periods=1).over("symbol")
                    - pl.col(factor).rolling_min(_RANGE_WINDOW, min_periods=1).over("symbol")
                ).alias(f"_range_{factor}"),
            ])

        df_decel = df.with_columns(exprs)

        fragments: List[pl.DataFrame] = []

        for factor, thresholds in available.items():
            low_t = thresholds["low"]
            high_t = thresholds["high"]

            # 看涨减速: 因子在低位 + 仍在下降 + 但减速(加速度为正)
            bull_decel = df_decel.filter(
                (pl.col(factor) < low_t)                    # 在极端低位
                & (pl.col(f"_delta_{factor}") < 0)          # 仍在下降
                & (pl.col(f"_accel_{factor}") > 0)          # 但减速了
            ).with_columns([
                # 强度 = 加速度归一化 × 极端程度
                (
                    pl.col(f"_accel_{factor}").abs()
                    / (pl.col(f"_range_{factor}") + 1e-8)
                    * (1.0 - (pl.col(factor) - pl.col(factor).rolling_min(_RANGE_WINDOW, min_periods=1).over("symbol"))
                       / (pl.col(f"_range_{factor}") + 1e-8)).clip(0.0, 1.0)
                ).clip(0.0, 1.0).cast(pl.Float32).alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("critical", dtype=pl.Utf8).alias("event_type"),
                pl.lit(f"decel_bull_{factor}", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])

            # 看跌减速: 因子在高位 + 仍在上升 + 但减速(加速度为负)
            bear_decel = df_decel.filter(
                (pl.col(factor) > high_t)                   # 在极端高位
                & (pl.col(f"_delta_{factor}") > 0)          # 仍在上升
                & (pl.col(f"_accel_{factor}") < 0)          # 但减速了
            ).with_columns([
                (
                    pl.col(f"_accel_{factor}").abs()
                    / (pl.col(f"_range_{factor}") + 1e-8)
                    * ((pl.col(factor).rolling_max(_RANGE_WINDOW, min_periods=1).over("symbol") - pl.col(factor))
                       / (pl.col(f"_range_{factor}") + 1e-8)).clip(0.0, 1.0)
                ).clip(0.0, 1.0).cast(pl.Float32).alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("critical", dtype=pl.Utf8).alias("event_type"),
                pl.lit(f"decel_bear_{factor}", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])

            if not bull_decel.is_empty():
                fragments.append(bull_decel)
            if not bear_decel.is_empty():
                fragments.append(bear_decel)

        if not fragments:
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        result = pl.concat(fragments, how="diagonal_relaxed")
        logger.debug(f"Drift deceleration events: {len(result):,}")
        return result

    # ==================================================================
    # 3. Divergence Building (背离正在形成)
    # ==================================================================

    @staticmethod
    def _compute_divergence_building(df: pl.DataFrame) -> pl.DataFrame:
        """检测背离正在形成事件 — 价格接近前低但因子已更高

        关键: 价格还未创新低, 但已经接近前低, 而因子已经高于前低
        这意味着背离正在构建中, 如果价格真的创新低, 背离就确认了

        看涨背离形成 (Bull Divergence Building):
          - 价格接近20日低点 (close < 20日低点 × 1.05)
          - 因子已经高于5日低点 (factor > 5日低点)
          - 价格尚未创新低 (close > 20日低点)

        看跌背离形成 (Bear Divergence Building):
          - 价格接近20日高点 (close > 20日高点 × 0.95)
          - 因子已经低于5日高点 (factor < 5日高点)
          - 价格尚未创新高 (close < 20日高点)

        应用于: rsi1, rsi2, cci, macd, dif, jqd, k

        Intensity = (价格接近程度 + 因子背离程度) / 2
        """
        required = {"symbol", "date", "close"}
        if not required.issubset(set(df.columns)):
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        available_factors = [f for f in _DIV_FACTORS if f in df.columns]
        if len(available_factors) < 2:
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        # 计算价格极值
        price_exprs: List[pl.Expr] = [
            pl.col("close")
            .shift(5).rolling_min(20, min_periods=1).over("symbol")
            .alias("_price_min_20d"),
            pl.col("close")
            .shift(5).rolling_max(20, min_periods=1).over("symbol")
            .alias("_price_max_20d"),
            (
                pl.col("close").rolling_max(20, min_periods=1).over("symbol")
                - pl.col("close").rolling_min(20, min_periods=1).over("symbol")
            ).alias("_price_range_20d"),
        ]

        # 计算因子极值
        factor_exprs: List[pl.Expr] = []
        for factor in available_factors:
            factor_exprs.extend([
                pl.col(factor)
                .shift(1).rolling_min(5, min_periods=1).over("symbol")
                .alias(f"_fmin5_{factor}"),
                pl.col(factor)
                .shift(1).rolling_max(5, min_periods=1).over("symbol")
                .alias(f"_fmax5_{factor}"),
                (
                    pl.col(factor).rolling_max(20, min_periods=1).over("symbol")
                    - pl.col(factor).rolling_min(20, min_periods=1).over("symbol")
                ).alias(f"_frange_{factor}"),
            ])

        df_div = df.with_columns(price_exprs + factor_exprs)

        fragments: List[pl.DataFrame] = []

        for factor in available_factors:
            # 看涨背离形成: 价格接近前低但未创新低 + 因子已高于前低
            bull_build = df_div.filter(
                # 价格接近20日低点 (5%以内)
                (pl.col("close") < pl.col("_price_min_20d") * 1.05)
                # 但尚未创新低
                & (pl.col("close") > pl.col("_price_min_20d"))
                # 因子已高于5日低点 (背离正在形成)
                & (pl.col(factor) > pl.col(f"_fmin5_{factor}"))
            ).with_columns([
                # 价格接近程度 (越接近前低越强)
                (
                    1.0 - (pl.col("close") - pl.col("_price_min_20d"))
                    / (pl.col("_price_min_20d") * 0.05 + 1e-8)
                ).clip(0.0, 1.0).alias("_price_proximity"),
                # 因子背离程度
                (
                    (pl.col(factor) - pl.col(f"_fmin5_{factor}"))
                    / (pl.col(f"_frange_{factor}") + 1e-8)
                ).clip(0.0, 1.0).alias("_factor_div"),
            ]).with_columns([
                (
                    (pl.col("_price_proximity") + pl.col("_factor_div")) / 2.0
                ).clip(0.0, 1.0).cast(pl.Float32).alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("critical", dtype=pl.Utf8).alias("event_type"),
                pl.lit(f"div_build_bull_{factor}", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])

            # 看跌背离形成: 价格接近前高但未创新高 + 因子已低于前高
            bear_build = df_div.filter(
                (pl.col("close") > pl.col("_price_max_20d") * 0.95)
                & (pl.col("close") < pl.col("_price_max_20d"))
                & (pl.col(factor) < pl.col(f"_fmax5_{factor}"))
            ).with_columns([
                (
                    1.0 - (pl.col("_price_max_20d") - pl.col("close"))
                    / (pl.col("_price_max_20d") * 0.05 + 1e-8)
                ).clip(0.0, 1.0).alias("_price_proximity"),
                (
                    (pl.col(f"_fmax5_{factor}") - pl.col(factor))
                    / (pl.col(f"_frange_{factor}") + 1e-8)
                ).clip(0.0, 1.0).alias("_factor_div"),
            ]).with_columns([
                (
                    (pl.col("_price_proximity") + pl.col("_factor_div")) / 2.0
                ).clip(0.0, 1.0).cast(pl.Float32).alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("critical", dtype=pl.Utf8).alias("event_type"),
                pl.lit(f"div_build_bear_{factor}", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])

            if not bull_build.is_empty():
                fragments.append(bull_build)
            if not bear_build.is_empty():
                fragments.append(bear_build)

        if not fragments:
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        result = pl.concat(fragments, how="diagonal_relaxed")
        logger.debug(f"Divergence building events: {len(result):,}")
        return result

    # ==================================================================
    # 4. Critical Sync (临界同步)
    # ==================================================================

    @staticmethod
    def _compute_critical_sync(df: pl.DataFrame) -> pl.DataFrame:
        """检测多因子临界同步事件 — 最强领先信号

        关键: 多个因子同时进入临界setup状态, 共同指向即将发生的方向

        看涨临界同步 (>=3个条件满足):
        1. RSI在低位减速 (rsi1 < 40 且 accel > 0)
        2. MACD柱改善但仍在负值 (macd < 0 且 macd > macd.shift(1))
        3. BB位置在低位且收缩 (bb < 0.3 且 band_width下降)
        4. ADX低位上升 (adx < 25 且 adx > adx.shift(1))
        5. VOL不萎缩 (vol/mavol5 > 0.8)
        6. CCI在低位减速 (cci < 0 且 accel > 0)

        看跌临界同步 (>=3个条件满足):
        1. RSI在高位减速 (rsi1 > 60 且 accel < 0)
        2. MACD柱恶化但仍在正值 (macd > 0 且 macd < macd.shift(1))
        3. BB位置在高位且收缩 (bb > 0.7 且 band_width下降)
        4. ADX高位下降 (adx > 25 且 adx < adx.shift(1))
        5. VOL萎缩 (vol/mavol5 < 0.8)
        6. CCI在高位减速 (cci > 0 且 accel < 0)
        """
        required = {
            "symbol", "date", "rsi1", "macd", "cci", "adx", "bb",
            "band_width", "vol", "mavol5",
        }
        if not required.issubset(set(df.columns)):
            missing = required - set(df.columns)
            logger.debug(f"Critical sync: missing columns {missing}")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        vol_ratio = pl.col("vol") / (pl.col("mavol5") + 1e-8)
        vol_ratio_prev = vol_ratio.shift(1).over("symbol")

        # 因子加速度
        rsi1_accel = pl.col("rsi1").diff().over("symbol") - pl.col("rsi1").diff().over("symbol").shift(1).over("symbol")
        cci_accel = pl.col("cci").diff().over("symbol") - pl.col("cci").diff().over("symbol").shift(1).over("symbol")
        bw_diff = pl.col("band_width").diff().over("symbol")

        df_sync = df.with_columns([
            # === 看涨临界条件 ===
            # 1. RSI在低位减速
            (
                (pl.col("rsi1") < 40) & (rsi1_accel > 0)
            ).cast(pl.Int32).alias("_bull_rsi_decel"),
            # 2. MACD柱改善但仍在负值
            (
                (pl.col("macd") < 0)
                & (pl.col("macd") > pl.col("macd").shift(1).over("symbol"))
            ).cast(pl.Int32).alias("_bull_macd_improve"),
            # 3. BB位置在低位且收缩
            (
                (pl.col("bb") < 0.3) & (bw_diff < 0)
            ).cast(pl.Int32).alias("_bull_bb_compress"),
            # 4. ADX低位上升
            (
                (pl.col("adx") < 25)
                & (pl.col("adx") > pl.col("adx").shift(1).over("symbol"))
            ).cast(pl.Int32).alias("_bull_adx_rise"),
            # 5. VOL不萎缩
            (vol_ratio > 0.8).cast(pl.Int32).alias("_bull_vol_ok"),
            # 6. CCI在低位减速
            (
                (pl.col("cci") < 0) & (cci_accel > 0)
            ).cast(pl.Int32).alias("_bull_cci_decel"),

            # === 看跌临界条件 ===
            # 1. RSI在高位减速
            (
                (pl.col("rsi1") > 60) & (rsi1_accel < 0)
            ).cast(pl.Int32).alias("_bear_rsi_decel"),
            # 2. MACD柱恶化但仍在正值
            (
                (pl.col("macd") > 0)
                & (pl.col("macd") < pl.col("macd").shift(1).over("symbol"))
            ).cast(pl.Int32).alias("_bear_macd_worse"),
            # 3. BB位置在高位且收缩
            (
                (pl.col("bb") > 0.7) & (bw_diff < 0)
            ).cast(pl.Int32).alias("_bear_bb_compress"),
            # 4. ADX高位下降
            (
                (pl.col("adx") > 25)
                & (pl.col("adx") < pl.col("adx").shift(1).over("symbol"))
            ).cast(pl.Int32).alias("_bear_adx_fall"),
            # 5. VOL萎缩
            (vol_ratio < 0.8).cast(pl.Int32).alias("_bear_vol_shrink"),
            # 6. CCI在高位减速
            (
                (pl.col("cci") > 0) & (cci_accel < 0)
            ).cast(pl.Int32).alias("_bear_cci_decel"),
        ]).with_columns([
            # 看涨同步计数
            (
                pl.col("_bull_rsi_decel") + pl.col("_bull_macd_improve")
                + pl.col("_bull_bb_compress") + pl.col("_bull_adx_rise")
                + pl.col("_bull_vol_ok") + pl.col("_bull_cci_decel")
            ).alias("_bull_sync_count"),
            # 看跌同步计数
            (
                pl.col("_bear_rsi_decel") + pl.col("_bear_macd_worse")
                + pl.col("_bear_bb_compress") + pl.col("_bear_adx_fall")
                + pl.col("_bear_vol_shrink") + pl.col("_bear_cci_decel")
            ).alias("_bear_sync_count"),
        ])

        fragments: List[pl.DataFrame] = []

        # 看涨临界同步: >=3个条件满足
        bull_sync = df_sync.filter(pl.col("_bull_sync_count") >= 3)
        if not bull_sync.is_empty():
            bull_result = bull_sync.with_columns([
                (pl.col("_bull_sync_count") / 6.0)
                .clip(0.0, 1.0)
                .cast(pl.Float32)
                .alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("critical", dtype=pl.Utf8).alias("event_type"),
                pl.lit("sync_bull", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])
            fragments.append(bull_result)

        # 看跌临界同步: >=3个条件满足
        bear_sync = df_sync.filter(pl.col("_bear_sync_count") >= 3)
        if not bear_sync.is_empty():
            bear_result = bear_sync.with_columns([
                (pl.col("_bear_sync_count") / 6.0)
                .clip(0.0, 1.0)
                .cast(pl.Float32)
                .alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("critical", dtype=pl.Utf8).alias("event_type"),
                pl.lit("sync_bear", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])
            fragments.append(bear_result)

        if not fragments:
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        result = pl.concat(fragments, how="diagonal_relaxed")
        logger.debug(f"Critical sync events: {len(result):,}")
        return result

    # ==================================================================
    # Stats
    # ==================================================================

    @staticmethod
    def stats() -> Dict:
        """Return statistics about stored critical events."""
        base = PathGuard.get_events_path("critical")
        result: Dict = {
            "partition_count": 0,
            "total_records": 0,
            "event_types": {},
        }

        if not base.exists():
            return result

        parquet_files = sorted(base.glob("**/data.parquet"))
        result["partition_count"] = len(parquet_files)

        total = 0
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(pf, columns=["date", "event_name"])
                total += len(df)
            except Exception as e:
                logger.warning(f"Error reading {pf}: {e}")

        result["total_records"] = total
        return result
