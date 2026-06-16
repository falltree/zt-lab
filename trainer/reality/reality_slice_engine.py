"""Reality Slice Engine - ACOS 2.1-6 生态切片引擎。

从Market Snapshot数据自动生成生态切片，三维度+特殊标记:
- Regime: Bull / Bear / Range / Panic / Euphoria
- Theme Dominance: single_dominant / dual_dominant / high_rotation / low_rotation / mixed
- Style Slice: growth / value / microcap / dividend / neutral
- Special Flags: panic / meltdown / microcap_crash / theme_mania + 手动事件

数据源: storage/market/market_snapshot/market_snapshot_history.parquet
输出: storage/reality/slices/reality_library.parquet
"""
import polars as pl
import numpy as np
from typing import Optional
from core.path_guard import PathGuard
from core.logger import Logger
from core.state_manager import StateManager

logger = Logger.get_logger("reality_slice_engine", "trainhub")

# ---------------------------------------------------------------------------
# Manual historical events
# ---------------------------------------------------------------------------
MANUAL_EVENTS: list[dict] = [
    {"date": "2016-01-04", "event_type": "circuit_breaker", "description": "A股熔断机制触发"},
    {"date": "2016-01-07", "event_type": "circuit_breaker", "description": "A股二次熔断提前收盘"},
    {"date": "2020-02-03", "event_type": "covid_crash", "description": "新冠疫情开盘暴跌"},
    {"date": "2020-03-09", "event_type": "covid_crash", "description": "全球疫情恐慌"},
    {"date": "2020-06-12", "event_type": "new_registration", "description": "创业板注册制落地"},
    {"date": "2024-04-15", "event_type": "microcap_frenzy", "description": "微盘股新国九条冲击"},
    {"date": "2024-09-24", "event_type": "policy_reversal", "description": "政策大逆转暴涨"},
]

# ---------------------------------------------------------------------------
# Regime thresholds
# ---------------------------------------------------------------------------
_TREND_SCORE_BULL = 0.5
_TREND_SCORE_BEAR = -0.5
_BREADTH_BULL = 0.55
_BREADTH_BEAR = 0.45
_BREADTH_PANIC = 0.3
_BREADTH_EUPHORIA = 0.7
_VOLATILITY_PERCENTILE = 95

# ---------------------------------------------------------------------------
# Theme thresholds
# ---------------------------------------------------------------------------
_THEME_SINGLE_DOMINANT = 0.35
_THEME_DUAL_DOMINANT = 0.25
_THEME_ROTATION_HIGH_PCT = 75
_THEME_ROTATION_LOW_PCT = 25

# ---------------------------------------------------------------------------
# Style thresholds
# ---------------------------------------------------------------------------
_STYLE_GROWTH_ADVANTAGE = 0.02
_STYLE_MICROCAP_ADVANTAGE = 0.0
_STYLE_DIVIDEND_ADVANTAGE = 0.02

# ---------------------------------------------------------------------------
# Special flag percentile thresholds
# ---------------------------------------------------------------------------
_SPECIAL_VOLATILITY_PCT = 95
_SPECIAL_BREADTH_LOW_PCT = 5
_SPECIAL_MICROCAP_DROP_PCT = 5
_SPECIAL_THEME_HEAT_PCT = 95


class RealitySliceEngine:
    """ACOS 2.1-6 生态切片引擎。

    从Market Snapshot自动生成三维度生态切片 + 特殊标记，
    为Civilization Engine提供环境分类依据。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def build_reality_library(cls, market_snapshot_df: Optional[pl.DataFrame] = None) -> pl.DataFrame:
        """构建完整的Reality Library。

        Args:
            market_snapshot_df: 可选的Market Snapshot数据，不传则从文件读取。

        Returns:
            包含 date, regime, theme, style, special_flags 列的DataFrame。
        """
        logger.info("Building reality library ...")

        if market_snapshot_df is None:
            market_snapshot_df = cls._load_market_snapshot()

        if market_snapshot_df is None or market_snapshot_df.is_empty():
            logger.warning("Market snapshot data is empty, cannot build reality library")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "regime": pl.Utf8,
                "theme": pl.Utf8,
                "style": pl.Utf8,
                "special_flags": pl.Utf8,
            })

        df = market_snapshot_df.sort("date")

        # Pre-compute percentile thresholds on the full dataset
        thresholds = cls._compute_thresholds(df)

        # Compute trend_score (needs cs300 / market 60d return proxy)
        df = cls._add_trend_score(df)

        # Build slices row-by-row using vectorized polars expressions
        df = df.with_columns([
            cls._regime_expr(thresholds).alias("regime"),
            cls._theme_expr(thresholds).alias("theme"),
            cls._style_expr().alias("style"),
            cls._special_expr(thresholds).alias("special_flags"),
        ])

        # Overlay manual events
        df = cls._overlay_manual_events(df)

        library = df.select(["date", "regime", "theme", "style", "special_flags"])

        n = library.height
        logger.info(f"Reality library built: {n} dates")

        # 自动保存
        cls.save_library(library)

        return library

    @classmethod
    def get_regime(cls, snapshot_row: dict) -> str:
        """判断单条Market Snapshot行的Regime状态。

        Args:
            snapshot_row: 单行数据（dict-like）。

        Returns:
            Regime字符串: bull / bear / range / panic / euphoria
        """
        trend_score = snapshot_row.get("trend_score", 0.0)
        breadth = snapshot_row.get("market_breadth", 0.5)
        volatility = snapshot_row.get("market_volatility", 0.0)

        # Panic / Euphoria require extreme volatility
        # Since we don't have percentile context for a single row, use absolute thresholds
        if volatility > 0.025 and breadth < _BREADTH_PANIC:
            return "panic"
        if volatility > 0.025 and breadth > _BREADTH_EUPHORIA:
            return "euphoria"

        if trend_score > _TREND_SCORE_BULL and breadth > _BREADTH_BULL:
            return "bull"
        if trend_score < _TREND_SCORE_BEAR and breadth < _BREADTH_BEAR:
            return "bear"

        return "range"

    @classmethod
    def get_theme_dominance(cls, snapshot_row: dict) -> str:
        """判断单条Market Snapshot行的Theme Dominance。

        Args:
            snapshot_row: 单行数据（dict-like）。

        Returns:
            Theme字符串: single_dominant / dual_dominant / high_rotation / low_rotation / mixed
        """
        # Gather theme strength fields
        theme_fields = [
            snapshot_row.get("tech_strength", 0.0),
            snapshot_row.get("speculative_strength", 0.0),
            snapshot_row.get("defensive_strength", 0.0),
            snapshot_row.get("cyclical_strength", 0.0),
            snapshot_row.get("financial_strength", 0.0),
        ]

        sorted_strengths = sorted(theme_fields, reverse=True)
        rotation = snapshot_row.get("theme_rotation", 0.0)

        if sorted_strengths[0] > _THEME_SINGLE_DOMINANT:
            return "single_dominant"
        if sorted_strengths[0] > _THEME_DUAL_DOMINANT and sorted_strengths[1] > _THEME_DUAL_DOMINANT:
            return "dual_dominant"

        # Rotation-based classification (use absolute thresholds for single row)
        if rotation > 600:
            return "high_rotation"
        if rotation < 200:
            return "low_rotation"

        return "mixed"

    @classmethod
    def get_style_slice(cls, snapshot_row: dict) -> str:
        """判断单条Market Snapshot行的Style Slice。

        Args:
            snapshot_row: 单行数据（dict-like）。

        Returns:
            Style字符串: growth / value / microcap / dividend / neutral
        """
        growth = snapshot_row.get("growth_strength", 0.0)
        value = snapshot_row.get("value_strength", 0.0)
        microcap = snapshot_row.get("microcap_strength", 0.0)
        largecap = snapshot_row.get("largecap_strength", 0.0)

        # Microcap: microcap outperforms largecap
        if microcap > largecap + _STYLE_MICROCAP_ADVANTAGE:
            return "microcap"

        # Growth vs Value
        if growth > value + _STYLE_GROWTH_ADVANTAGE:
            return "growth"
        if value > growth + _STYLE_GROWTH_ADVANTAGE:
            return "value"

        # Dividend proxy: defensive + value dominant
        defensive = snapshot_row.get("defensive_strength", 0.0)
        if value > growth and defensive > 0.3:
            return "dividend"

        return "neutral"

    @classmethod
    def get_special_flags(cls, snapshot_row: dict) -> str:
        """判断单条Market Snapshot行的Special Flags。

        Args:
            snapshot_row: 单行数据（dict-like）。

        Returns:
            逗号分隔的特殊标记字符串，无标记时为空字符串。
        """
        flags = []

        volatility = snapshot_row.get("market_volatility", 0.0)
        breadth = snapshot_row.get("market_breadth", 0.5)
        microcap = snapshot_row.get("microcap_strength", 0.0)
        largecap = snapshot_row.get("largecap_strength", 0.0)
        theme_heat = snapshot_row.get("theme_heat", 0.0)

        # Use absolute thresholds for single-row evaluation
        if volatility > 0.025 and breadth < 0.25:
            flags.append("panic")
        if volatility > 0.03 and breadth < 0.15:
            flags.append("meltdown")
        if microcap < largecap - 0.15 and breadth < 0.3:
            flags.append("microcap_crash")
        if theme_heat > 0.8 and volatility > 0.02:
            flags.append("theme_mania")

        return ",".join(flags)

    @classmethod
    def get_slice(cls, date_str: str) -> dict:
        """获取指定日期的生态切片。

        Args:
            date_str: 日期字符串，格式 YYYY-MM-DD 或 YYYYMMDD。

        Returns:
            {"date": ..., "regime": ..., "theme": ..., "style": ..., "special_flags": ...}
        """
        library = cls.load_library()
        if library.is_empty():
            return {}

        # Normalize date format
        if len(date_str) == 8 and date_str.isdigit():
            date_str = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

        from datetime import date as date_type
        parts = date_str.split("-")
        target_date = date_type(int(parts[0]), int(parts[1]), int(parts[2]))

        row = library.filter(pl.col("date") == target_date)
        if row.is_empty():
            return {}

        return {
            "date": str(row["date"][0]),
            "regime": row["regime"][0],
            "theme": row["theme"][0],
            "style": row["style"][0],
            "special_flags": row["special_flags"][0],
        }

    @classmethod
    def get_slices_for_regime(cls, regime: str) -> list[str]:
        """获取指定Regime的所有日期。

        Args:
            regime: Regime名称 (bull/bear/range/panic/euphoria)。

        Returns:
            日期字符串列表。
        """
        library = cls.load_library()
        if library.is_empty():
            return []

        filtered = library.filter(pl.col("regime") == regime)
        return [str(d) for d in filtered["date"].to_list()]

    @classmethod
    def update_incremental(cls) -> pl.DataFrame:
        """增量更新Reality Library。

        仅处理Market Snapshot中新增的日期。

        Returns:
            更新后的完整Reality Library。
        """
        existing = cls.load_library()
        snapshot = cls._load_market_snapshot()

        if snapshot is None or snapshot.is_empty():
            logger.warning("No market snapshot data available for incremental update")
            return existing

        if existing.is_empty():
            return cls.build_reality_library(snapshot)

        # Find new dates
        existing_dates = set(existing["date"].to_list())
        new_snapshot = snapshot.filter(~pl.col("date").is_in(list(existing_dates)))

        if new_snapshot.is_empty():
            logger.info("Reality library is up-to-date, no new dates to process")
            return existing

        logger.info(f"Incremental update: {new_snapshot.height} new dates")

        # Build slices for new dates only
        new_library = cls.build_reality_library(new_snapshot)

        # Combine and sort
        combined = pl.concat([existing, new_library]).sort("date")
        cls.save_library(combined)

        # Update state
        latest_date = str(combined["date"].max())
        StateManager.set_last_update("reality_library", latest_date)
        StateManager.save()

        return combined

    @classmethod
    def save_library(cls, library_df: pl.DataFrame) -> None:
        """保存Reality Library到parquet文件。

        Args:
            library_df: Reality Library DataFrame。
        """
        path = PathGuard.get_reality_slice_path("reality_library.parquet")
        PathGuard.write_parquet(library_df, path)
        logger.info(f"Reality library saved: {library_df.height} dates -> {path}")

    @classmethod
    def load_library(cls) -> pl.DataFrame:
        """加载Reality Library。

        Returns:
            Reality Library DataFrame，文件不存在时返回空DataFrame。
        """
        path = PathGuard.get_reality_slice_path("reality_library.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema={
                "date": pl.Date,
                "regime": pl.Utf8,
                "theme": pl.Utf8,
                "style": pl.Utf8,
                "special_flags": pl.Utf8,
            })
        return PathGuard.read_parquet(path)

    @classmethod
    def stats(cls) -> dict:
        """返回Reality Library统计信息。

        Returns:
            包含各维度分布的统计字典。
        """
        library = cls.load_library()
        if library.is_empty():
            return {"total_dates": 0, "regime_distribution": {}, "theme_distribution": {},
                    "style_distribution": {}, "special_events": 0, "date_range": None}

        regime_dist = library.group_by("regime").agg(pl.len().alias("count")).to_dict(as_series=False)
        theme_dist = library.group_by("theme").agg(pl.len().alias("count")).to_dict(as_series=False)
        style_dist = library.group_by("style").agg(pl.len().alias("count")).to_dict(as_series=False)

        special_count = library.filter(pl.col("special_flags") != "").height

        return {
            "total_dates": library.height,
            "date_range": f"{library['date'].min()} ~ {library['date'].max()}",
            "regime_distribution": dict(zip(regime_dist["regime"], regime_dist["count"])),
            "theme_distribution": dict(zip(theme_dist["theme"], theme_dist["count"])),
            "style_distribution": dict(zip(style_dist["style"], style_dist["count"])),
            "special_events": special_count,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_market_snapshot(cls) -> Optional[pl.DataFrame]:
        """从文件加载Market Snapshot数据。"""
        path = PathGuard.get_project_root() / "storage" / "market" / "market_snapshot_history.parquet"
        if not PathGuard.exists(path):
            logger.warning(f"Market snapshot file not found: {path}")
            return None
        return PathGuard.read_parquet(path)

    @classmethod
    def _compute_thresholds(cls, df: pl.DataFrame) -> dict:
        """基于全量数据计算百分位阈值。

        Returns:
            包含各维度阈值的字典。
        """
        # Compute percentiles using numpy for efficiency
        vol = df["market_volatility"].drop_nulls().to_numpy()
        rot = df["theme_rotation"].drop_nulls().to_numpy()
        mcap = df["microcap_strength"].drop_nulls().to_numpy()
        lcap = df["largecap_strength"].drop_nulls().to_numpy()
        heat = df["theme_heat"].drop_nulls().to_numpy()
        breadth = df["market_breadth"].drop_nulls().to_numpy()

        thresholds = {
            "volatility_p95": float(np.percentile(vol, _SPECIAL_VOLATILITY_PCT)) if len(vol) > 10 else 0.025,
            "volatility_p50": float(np.percentile(vol, 50)) if len(vol) > 10 else 0.012,
            "rotation_p75": float(np.percentile(rot, _THEME_ROTATION_HIGH_PCT)) if len(rot) > 10 else 600.0,
            "rotation_p25": float(np.percentile(rot, _THEME_ROTATION_LOW_PCT)) if len(rot) > 10 else 200.0,
            "microcap_drop_p5": float(np.percentile(mcap - lcap, _SPECIAL_MICROCAP_DROP_PCT)) if len(mcap) > 10 else -0.15,
            "theme_heat_p95": float(np.percentile(heat, _SPECIAL_THEME_HEAT_PCT)) if len(heat) > 10 else 0.8,
            "breadth_p5": float(np.percentile(breadth, _SPECIAL_BREADTH_LOW_PCT)) if len(breadth) > 10 else 0.25,
        }

        logger.debug(f"Computed thresholds: {thresholds}")
        return thresholds

    @classmethod
    def _add_trend_score(cls, df: pl.DataFrame) -> pl.DataFrame:
        """添加trend_score列。

        trend_score = 0.5 * sign(market_return_60d) + 0.5 * sign(cs300_return_60d)

        由于Market Snapshot中没有cs300_return_60d，使用market_return_60d作为代理。
        当market_return_60d有效时，trend_score = sign(market_return_60d)。
        """
        return df.with_columns(
            pl.when(pl.col("market_return_60d").is_not_null() & (pl.col("market_return_60d") != 0.0))
            .then(pl.col("market_return_60d").sign())
            .otherwise(
                pl.when(pl.col("market_return_20d").is_not_null() & (pl.col("market_return_20d") != 0.0))
                .then(pl.col("market_return_20d").sign() * 0.5)
                .otherwise(pl.lit(0.0))
            )
            .alias("trend_score")
        )

    @classmethod
    def _regime_expr(cls, thresholds: dict) -> pl.Expr:
        """生成Regime分类的Polars表达式。

        优先级: Panic > Euphoria > Bull > Bear > Range
        """
        vol_p95 = thresholds["volatility_p95"]

        return (
            pl.when(
                (pl.col("market_volatility") > vol_p95) &
                (pl.col("market_breadth") < _BREADTH_PANIC)
            ).then(pl.lit("panic"))
            .when(
                (pl.col("market_volatility") > vol_p95) &
                (pl.col("market_breadth") > _BREADTH_EUPHORIA)
            ).then(pl.lit("euphoria"))
            .when(
                (pl.col("trend_score") > _TREND_SCORE_BULL) &
                (pl.col("market_breadth") > _BREADTH_BULL)
            ).then(pl.lit("bull"))
            .when(
                (pl.col("trend_score") < _TREND_SCORE_BEAR) &
                (pl.col("market_breadth") < _BREADTH_BEAR)
            ).then(pl.lit("bear"))
            .otherwise(pl.lit("range"))
        )

    @classmethod
    def _theme_expr(cls, thresholds: dict) -> pl.Expr:
        """生成Theme Dominance分类的Polars表达式。

        基于行业/概念强度字段判断主题主导状态。
        """
        rot_p75 = thresholds["rotation_p75"]
        rot_p25 = thresholds["rotation_p25"]

        # Compute max and second-max of the theme strength fields
        theme_cols = ["tech_strength", "speculative_strength", "defensive_strength",
                      "cyclical_strength", "financial_strength"]

        max_strength = pl.max_horizontal([pl.col(c) for c in theme_cols])

        # For second-max: sum all, subtract max, then take max of remaining
        # More robust: use a fold approach
        second_max = (
            pl.concat_list([pl.col(c) for c in theme_cols])
            .list.sort(descending=True)
            .list.get(1)
        )

        return (
            pl.when(max_strength > _THEME_SINGLE_DOMINANT)
            .then(pl.lit("single_dominant"))
            .when(
                (max_strength > _THEME_DUAL_DOMINANT) &
                (second_max > _THEME_DUAL_DOMINANT)
            )
            .then(pl.lit("dual_dominant"))
            .when(pl.col("theme_rotation") > rot_p75)
            .then(pl.lit("high_rotation"))
            .when(pl.col("theme_rotation") < rot_p25)
            .then(pl.lit("low_rotation"))
            .otherwise(pl.lit("mixed"))
        )

    @classmethod
    def _style_expr(cls) -> pl.Expr:
        """生成Style Slice分类的Polars表达式。"""
        return (
            pl.when(
                pl.col("microcap_strength") > pl.col("largecap_strength") + _STYLE_MICROCAP_ADVANTAGE
            ).then(pl.lit("microcap"))
            .when(
                pl.col("growth_strength") > pl.col("value_strength") + _STYLE_GROWTH_ADVANTAGE
            ).then(pl.lit("growth"))
            .when(
                pl.col("value_strength") > pl.col("growth_strength") + _STYLE_GROWTH_ADVANTAGE
            ).then(pl.lit("value"))
            .when(
                (pl.col("value_strength") > pl.col("growth_strength")) &
                (pl.col("defensive_strength") > 0.3)
            ).then(pl.lit("dividend"))
            .otherwise(pl.lit("neutral"))
        )

    @classmethod
    def _special_expr(cls, thresholds: dict) -> pl.Expr:
        """生成Special Flags的Polars表达式。

        自动检测: panic / meltdown / microcap_crash / theme_mania
        """
        vol_p95 = thresholds["volatility_p95"]
        breadth_p5 = thresholds["breadth_p5"]
        mcap_drop_p5 = thresholds["microcap_drop_p5"]
        heat_p95 = thresholds["theme_heat_p95"]

        # Build each flag as a separate expression, then combine
        panic_flag = (
            pl.when(
                (pl.col("market_volatility") > vol_p95) &
                (pl.col("market_breadth") < breadth_p5)
            ).then(pl.lit("panic"))
            .otherwise(pl.lit(""))
        )

        meltdown_flag = (
            pl.when(
                (pl.col("market_volatility") > vol_p95 * 1.2) &
                (pl.col("market_breadth") < breadth_p5 * 0.6)
            ).then(pl.lit("meltdown"))
            .otherwise(pl.lit(""))
        )

        microcap_crash_flag = (
            pl.when(
                (pl.col("microcap_strength") - pl.col("largecap_strength") < mcap_drop_p5) &
                (pl.col("market_breadth") < 0.3)
            ).then(pl.lit("microcap_crash"))
            .otherwise(pl.lit(""))
        )

        theme_mania_flag = (
            pl.when(
                (pl.col("theme_heat") > heat_p95) &
                (pl.col("market_volatility") > thresholds["volatility_p50"])
            ).then(pl.lit("theme_mania"))
            .otherwise(pl.lit(""))
        )

        # Combine all non-empty flags with comma
        flags = pl.concat_list([panic_flag, meltdown_flag, microcap_crash_flag, theme_mania_flag])
        combined = (
            flags.list.eval(pl.element().filter(pl.element() != ""))
             .list.join(",")
        )

        return combined

    @classmethod
    def _overlay_manual_events(cls, df: pl.DataFrame) -> pl.DataFrame:
        """叠加手动历史事件到special_flags。

        Args:
            df: 已包含special_flags列的DataFrame。

        Returns:
            更新后的DataFrame。
        """
        for event in MANUAL_EVENTS:
            event_date = event["date"]
            event_type = event["event_type"]

            # Parse date
            try:
                event_date_parsed = pl.lit(event_date).str.to_date()
            except Exception:
                continue

            # Check if the date exists in our data
            mask = pl.col("date") == event_date_parsed

            # Append event_type to existing special_flags
            df = df.with_columns(
                pl.when(mask)
                .then(
                    pl.when(pl.col("special_flags") == "")
                    .then(pl.lit(event_type))
                    .otherwise(pl.col("special_flags") + pl.lit(",") + pl.lit(event_type))
                )
                .otherwise(pl.col("special_flags"))
                .alias("special_flags")
            )

        return df
