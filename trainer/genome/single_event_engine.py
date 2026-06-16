"""
Single Event Engine - ACOS 2.1-5
将33个CS因子转换为离散状态事件流

输入: CS因子数据 (33因子, 10组)
输出: Single Event Stream
  Schema: date, code, factor_id, state_id, transition_id, intensity

每个因子有3~5个离散状态, 状态使用uint8编码
intensity字段 0.0~1.0 表示状态适用强度
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from engines.cs.cs_engine import FACTOR_COLUMNS

logger = Logger.get_logger("single_event_engine", "trainhub")

# ---------------------------------------------------------------------------
# Factor → state mapping definitions
# ---------------------------------------------------------------------------

# State name → uint8 code (global, per-factor states are offset by group)
# We encode state_id as uint8 where the high nibble = factor_index,
# low nibble = state_index within that factor.  This keeps each factor's
# states in a compact range while still being globally unique.

# Factor group definitions: (factor_name, state_names)
FACTOR_STATES: Dict[str, List[str]] = {
    # Group 1: DMI
    "pdi":  ["TRENDING", "WEAKENING", "RANGING"],
    "mdi":  ["TRENDING", "WEAKENING", "RANGING"],
    "adx":  ["STRONG", "MODERATE", "WEAK"],
    # Group 2: DXQR
    "qd":   ["RISING", "NEUTRAL", "FALLING"],
    "sd":   ["RISING", "NEUTRAL", "FALLING"],
    "zd":   ["RISING", "NEUTRAL", "FALLING"],
    "jqd":  ["STRONG", "NEUTRAL", "WEAK"],
    "jsd":  ["STRONG", "NEUTRAL", "WEAK"],
    "jzd":  ["STRONG", "NEUTRAL", "WEAK"],
    # Group 3: ZLCC
    "zl1":  ["POSITIVE", "NEUTRAL", "NEGATIVE"],
    "zl2":  ["POSITIVE", "NEUTRAL", "NEGATIVE"],
    "zl3":  ["POSITIVE", "NEUTRAL", "NEGATIVE"],
    "zl6":  ["POSITIVE", "NEUTRAL", "NEGATIVE"],
    "zl12": ["POSITIVE", "NEUTRAL", "NEGATIVE"],
    # Group 4: RSI
    "rsi1": ["OVERSOLD", "BOUNCE", "NEUTRAL", "OVERBOUGHT", "COLLAPSE"],
    "rsi2": ["OVERSOLD", "BOUNCE", "NEUTRAL", "OVERBOUGHT", "COLLAPSE"],
    "rsi3": ["OVERSOLD", "BOUNCE", "NEUTRAL", "OVERBOUGHT", "COLLAPSE"],
    # Group 5: KDJ
    "k":    ["OVERSOLD", "NEUTRAL", "OVERBOUGHT"],
    "d":    ["OVERSOLD", "NEUTRAL", "OVERBOUGHT"],
    "j":    ["EXTREME_LOW", "NEUTRAL", "EXTREME_HIGH"],
    # Group 6: CCI
    "cci":  ["OVERSOLD", "NEUTRAL", "OVERBOUGHT"],
    # Group 7: ADTM
    "adtm": ["BEARISH", "RECOVERING", "BULLISH", "EXHAUSTING"],
    # Group 8: VOL
    "vol":    ["DRY", "NORMAL", "SURGE", "CLIMAX", "DECLINE"],
    "mavol5": ["RISING", "NEUTRAL", "FALLING"],
    "mavol35":["RISING", "NEUTRAL", "FALLING"],
    # Group 9: BOLL
    "band_width": ["SQUEEZE", "EXPANDING", "WIDE", "EXTREME", "NORMALIZING"],
    "bb":         ["ABOVE", "NEUTRAL", "BELOW"],
    # Group 10: MACD
    "dif":  ["POSITIVE", "NEUTRAL", "NEGATIVE"],
    "dea":  ["POSITIVE", "NEUTRAL", "NEGATIVE"],
    "macd": ["POSITIVE", "NEUTRAL", "NEGATIVE"],
}

# Ordered list matching FACTOR_COLUMNS
_ORDERED_FACTORS: List[str] = [f for f in FACTOR_COLUMNS if f in FACTOR_STATES]

# Build factor_index map (position in _ORDERED_FACTORS)
_FACTOR_INDEX: Dict[str, int] = {f: i for i, f in enumerate(_ORDERED_FACTORS)}


def _state_id(factor: str, state_name: str) -> int:
    """Encode factor_index (high nibble) + state_index (low nibble) → uint8."""
    fi = _FACTOR_INDEX[factor]
    si = FACTOR_STATES[factor].index(state_name)
    return (fi << 4) | si


# Pre-compute state_id lookup: factor → state_name → uint8
_STATE_ID_MAP: Dict[str, Dict[str, int]] = {
    factor: {sname: _state_id(factor, sname) for sname in states}
    for factor, states in FACTOR_STATES.items()
}

# ---------------------------------------------------------------------------
# State computation helpers (pure polars expressions)
# ---------------------------------------------------------------------------


def _expr_dmi_pdi() -> List[pl.Expr]:
    """pdi: TRENDING / WEAKENING / RANGING based on sign & crossover with mdi."""
    col = pl.col("pdi")
    mdi = pl.col("mdi")
    return [
        pl.when(col > mdi).then(0)       # TRENDING
         .when(col > 0).then(1)           # WEAKENING
         .otherwise(2)                    # RANGING
         .alias("pdi_state"),

        pl.when(col > mdi).then(
            pl.min_horizontal([(col - mdi) / (mdi.abs() + 1e-8), 1.0]).cast(pl.Float32)
        ).when(col > 0).then(
            (col / (col.abs() + mdi.abs() + 1e-8)).cast(pl.Float32)
        ).otherwise(
            pl.lit(0.0, dtype=pl.Float32)
        ).alias("pdi_intensity"),
    ]


def _expr_dmi_mdi() -> List[pl.Expr]:
    """mdi: TRENDING / WEAKENING / RANGING based on sign & crossover with pdi."""
    col = pl.col("mdi")
    pdi = pl.col("pdi")
    return [
        pl.when(col > pdi).then(0)       # TRENDING
         .when(col > 0).then(1)           # WEAKENING
         .otherwise(2)                    # RANGING
         .alias("mdi_state"),

        pl.when(col > pdi).then(
            pl.min_horizontal([(col - pdi) / (pdi.abs() + 1e-8), 1.0]).cast(pl.Float32)
        ).when(col > 0).then(
            (col / (col.abs() + pdi.abs() + 1e-8)).cast(pl.Float32)
        ).otherwise(
            pl.lit(0.0, dtype=pl.Float32)
        ).alias("mdi_intensity"),
    ]


def _expr_dmi_adx() -> List[pl.Expr]:
    """adx: STRONG / MODERATE / WEAK based on percentile thresholds."""
    col = pl.col("adx")
    p75 = col.quantile(0.75)
    p25 = col.quantile(0.25)
    return [
        pl.when(col > p75).then(0)        # STRONG
         .when(col > p25).then(1)          # MODERATE
         .otherwise(2)                     # WEAK
         .alias("adx_state"),

        pl.when(col > p75).then(
            ((col - p75) / (col.max() - p75 + 1e-8)).cast(pl.Float32)
        ).when(col > p25).then(
            ((col - p25) / (p75 - p25 + 1e-8) * 0.5).cast(pl.Float32)
        ).otherwise(
            (col / (p25 + 1e-8) * 0.3).cast(pl.Float32)
        ).alias("adx_intensity"),
    ]


def _expr_dxqr_direction(factor: str) -> List[pl.Expr]:
    """qd/sd/zd: RISING / NEUTRAL / FALLING based on sign."""
    col = pl.col(factor)
    return [
        pl.when(col > 0).then(0)          # RISING
         .when(col < 0).then(2)            # FALLING
         .otherwise(1)                     # NEUTRAL
         .alias(f"{factor}_state"),

        (col.abs() / (col.abs().max() + 1e-8)).cast(pl.Float32).alias(f"{factor}_intensity"),
    ]


def _expr_dxqr_strength(factor: str) -> List[pl.Expr]:
    """jqd/jsd/jzd: STRONG / NEUTRAL / WEAK based on percentile."""
    col = pl.col(factor)
    p75 = col.quantile(0.75)
    p25 = col.quantile(0.25)
    return [
        pl.when(col > p75).then(0)        # STRONG
         .when(col > p25).then(1)          # NEUTRAL
         .otherwise(2)                     # WEAK
         .alias(f"{factor}_state"),

        pl.when(col > p75).then(
            ((col - p75) / (col.max() - p75 + 1e-8)).cast(pl.Float32)
        ).when(col > p25).then(
            ((col - p25) / (p75 - p25 + 1e-8) * 0.5).cast(pl.Float32)
        ).otherwise(
            (col / (p25 + 1e-8) * 0.3).cast(pl.Float32)
        ).alias(f"{factor}_intensity"),
    ]


def _expr_zlcc(factor: str) -> List[pl.Expr]:
    """ZLCC: POSITIVE / NEUTRAL / NEGATIVE based on sign."""
    col = pl.col(factor)
    return [
        pl.when(col > 0).then(0)          # POSITIVE
         .when(col < 0).then(2)            # NEGATIVE
         .otherwise(1)                     # NEUTRAL
         .alias(f"{factor}_state"),

        (col.abs() / (col.abs().max() + 1e-8)).cast(pl.Float32).alias(f"{factor}_intensity"),
    ]


def _expr_rsi(factor: str) -> List[pl.Expr]:
    """RSI: OVERSOLD / BOUNCE / NEUTRAL / OVERBOUGHT / COLLAPSE (fixed thresholds 20/40/60/80)."""
    col = pl.col(factor)
    return [
        pl.when(col < 20).then(0)         # OVERSOLD
         .when(col < 40).then(1)           # BOUNCE
         .when(col < 60).then(2)           # NEUTRAL
         .when(col < 80).then(3)           # OVERBOUGHT
         .otherwise(4)                     # COLLAPSE
         .alias(f"{factor}_state"),

        pl.when(col < 20).then(
            ((20.0 - col) / 20.0).cast(pl.Float32)
        ).when(col < 40).then(
            ((col - 20.0) / 20.0).cast(pl.Float32)
        ).when(col < 60).then(
            pl.lit(0.5, dtype=pl.Float32)
        ).when(col < 80).then(
            ((80.0 - col) / 20.0).cast(pl.Float32)
        ).otherwise(
            ((col - 80.0) / 20.0).cast(pl.Float32)
        ).alias(f"{factor}_intensity"),
    ]


def _expr_kdj_kd(factor: str) -> List[pl.Expr]:
    """k/d: OVERSOLD / NEUTRAL / OVERBOUGHT (fixed thresholds 20/80)."""
    col = pl.col(factor)
    return [
        pl.when(col < 20).then(0)         # OVERSOLD
         .when(col > 80).then(2)           # OVERBOUGHT
         .otherwise(1)                     # NEUTRAL
         .alias(f"{factor}_state"),

        pl.when(col < 20).then(
            ((20.0 - col) / 20.0).cast(pl.Float32)
        ).when(col > 80).then(
            ((col - 80.0) / 20.0).cast(pl.Float32)
        ).otherwise(
            (1.0 - (col - 50.0).abs() / 30.0).cast(pl.Float32)
        ).alias(f"{factor}_intensity"),
    ]


def _expr_kdj_j() -> List[pl.Expr]:
    """j: EXTREME_LOW / NEUTRAL / EXTREME_HIGH (thresholds 0/100)."""
    col = pl.col("j")
    return [
        pl.when(col < 0).then(0)          # EXTREME_LOW
         .when(col > 100).then(2)          # EXTREME_HIGH
         .otherwise(1)                     # NEUTRAL
         .alias("j_state"),

        pl.when(col < 0).then(
            ((-col) / 50.0).cast(pl.Float32)
        ).when(col > 100).then(
            ((col - 100.0) / 50.0).cast(pl.Float32)
        ).otherwise(
            ((col - 50.0).abs() / 50.0).cast(pl.Float32)
        ).alias("j_intensity"),
    ]


def _expr_cci() -> List[pl.Expr]:
    """CCI: OVERSOLD / NEUTRAL / OVERBOUGHT (percentile thresholds)."""
    col = pl.col("cci")
    p80 = col.quantile(0.80)
    p20 = col.quantile(0.20)
    return [
        pl.when(col < p20).then(0)        # OVERSOLD
         .when(col > p80).then(2)          # OVERBOUGHT
         .otherwise(1)                     # NEUTRAL
         .alias("cci_state"),

        pl.when(col < p20).then(
            ((p20 - col) / (p20 - col.min() + 1e-8)).cast(pl.Float32)
        ).when(col > p80).then(
            ((col - p80) / (col.max() - p80 + 1e-8)).cast(pl.Float32)
        ).otherwise(
            pl.lit(0.5, dtype=pl.Float32)
        ).alias("cci_intensity"),
    ]


def _expr_adtm() -> List[pl.Expr]:
    """ADTM: BEARISH / RECOVERING / BULLISH / EXHAUSTING (fixed thresholds -0.5/0/0.5)."""
    col = pl.col("adtm")
    return [
        pl.when(col < -0.5).then(0)       # BEARISH
         .when(col < 0).then(1)            # RECOVERING
         .when(col < 0.5).then(2)          # BULLISH
         .otherwise(3)                     # EXHAUSTING
         .alias("adtm_state"),

        pl.when(col < -0.5).then(
            ((-0.5 - col) / 0.5).cast(pl.Float32)
        ).when(col < 0).then(
            ((col + 0.5) / 0.5).cast(pl.Float32)
        ).when(col < 0.5).then(
            (col / 0.5).cast(pl.Float32)
        ).otherwise(
            ((col - 0.5) / 0.5).cast(pl.Float32)
        ).alias("adtm_intensity"),
    ]


def _expr_vol() -> List[pl.Expr]:
    """vol: DRY / NORMAL / SURGE / CLIMAX / DECLINE (ratio to mavol5)."""
    col = pl.col("vol")
    mavol5 = pl.col("mavol5")
    ratio = col / (mavol5 + 1e-8)
    return [
        pl.when(ratio < 0.5).then(0)      # DRY
         .when(ratio < 1.5).then(1)        # NORMAL
         .when(ratio < 3.0).then(2)        # SURGE
         .when(ratio < 5.0).then(3)        # CLIMAX
         .otherwise(4)                     # DECLINE (>5x = extreme, likely abnormal)
         .alias("vol_state"),

        pl.when(ratio < 0.5).then(
            ((0.5 - ratio) / 0.5).cast(pl.Float32)
        ).when(ratio < 1.5).then(
            (1.0 - (ratio - 1.0).abs() / 0.5).cast(pl.Float32)
        ).when(ratio < 3.0).then(
            ((ratio - 1.5) / 1.5).cast(pl.Float32)
        ).when(ratio < 5.0).then(
            ((ratio - 3.0) / 2.0).cast(pl.Float32)
        ).otherwise(
            pl.lit(1.0, dtype=pl.Float32)
        ).alias("vol_intensity"),
    ]


def _expr_vol_ma(factor: str) -> List[pl.Expr]:
    """mavol5/mavol35: RISING / NEUTRAL / FALLING based on ratio to longer MA."""
    col = pl.col(factor)
    # Use self ratio: compare to own lag via percentile of recent values
    p75 = col.quantile(0.75)
    p25 = col.quantile(0.25)
    return [
        pl.when(col > p75).then(0)        # RISING
         .when(col < p25).then(2)          # FALLING
         .otherwise(1)                     # NEUTRAL
         .alias(f"{factor}_state"),

        pl.when(col > p75).then(
            ((col - p75) / (col.max() - p75 + 1e-8)).cast(pl.Float32)
        ).when(col < p25).then(
            ((p25 - col) / (p25 - col.min() + 1e-8)).cast(pl.Float32)
        ).otherwise(
            pl.lit(0.5, dtype=pl.Float32)
        ).alias(f"{factor}_intensity"),
    ]


def _expr_boll_band_width() -> List[pl.Expr]:
    """band_width: SQUEEZE / EXPANDING / WIDE / EXTREME / NORMALIZING (percentile)."""
    col = pl.col("band_width")
    p10 = col.quantile(0.10)
    p30 = col.quantile(0.30)
    p70 = col.quantile(0.70)
    p90 = col.quantile(0.90)
    return [
        pl.when(col < p10).then(0)        # SQUEEZE
         .when(col < p30).then(1)          # EXPANDING
         .when(col < p70).then(2)          # WIDE
         .when(col < p90).then(3)          # EXTREME
         .otherwise(4)                     # NORMALIZING
         .alias("band_width_state"),

        pl.when(col < p10).then(
            ((p10 - col) / (p10 - col.min() + 1e-8)).cast(pl.Float32)
        ).when(col < p30).then(
            ((col - p10) / (p30 - p10 + 1e-8)).cast(pl.Float32)
        ).when(col < p70).then(
            pl.lit(0.5, dtype=pl.Float32)
        ).when(col < p90).then(
            ((col - p70) / (p90 - p70 + 1e-8)).cast(pl.Float32)
        ).otherwise(
            ((col - p90) / (col.max() - p90 + 1e-8)).cast(pl.Float32)
        ).alias("band_width_intensity"),
    ]


def _expr_boll_bb() -> List[pl.Expr]:
    """bb (bollinger %b): ABOVE / NEUTRAL / BELOW (fixed thresholds 0.8/0.2)."""
    col = pl.col("bb")
    return [
        pl.when(col > 0.8).then(0)        # ABOVE
         .when(col < 0.2).then(2)          # BELOW
         .otherwise(1)                     # NEUTRAL
         .alias("bb_state"),

        pl.when(col > 0.8).then(
            ((col - 0.8) / 0.2).cast(pl.Float32)
        ).when(col < 0.2).then(
            ((0.2 - col) / 0.2).cast(pl.Float32)
        ).otherwise(
            (1.0 - (col - 0.5).abs() / 0.3).cast(pl.Float32)
        ).alias("bb_intensity"),
    ]


def _expr_macd_signal(factor: str) -> List[pl.Expr]:
    """dif/dea/macd: POSITIVE / NEUTRAL / NEGATIVE based on sign."""
    col = pl.col(factor)
    return [
        pl.when(col > 0).then(0)          # POSITIVE
         .when(col < 0).then(2)            # NEGATIVE
         .otherwise(1)                     # NEUTRAL
         .alias(f"{factor}_state"),

        (col.abs() / (col.abs().max() + 1e-8)).cast(pl.Float32).alias(f"{factor}_intensity"),
    ]


# Master expression builder: factor → list of polars expressions
_EXPR_BUILDERS: Dict[str, object] = {
    "pdi":  _expr_dmi_pdi,
    "mdi":  _expr_dmi_mdi,
    "adx":  _expr_dmi_adx,
    "qd":   lambda: _expr_dxqr_direction("qd"),
    "sd":   lambda: _expr_dxqr_direction("sd"),
    "zd":   lambda: _expr_dxqr_direction("zd"),
    "jqd":  lambda: _expr_dxqr_strength("jqd"),
    "jsd":  lambda: _expr_dxqr_strength("jsd"),
    "jzd":  lambda: _expr_dxqr_strength("jzd"),
    "zl1":  lambda: _expr_zlcc("zl1"),
    "zl2":  lambda: _expr_zlcc("zl2"),
    "zl3":  lambda: _expr_zlcc("zl3"),
    "zl6":  lambda: _expr_zlcc("zl6"),
    "zl12": lambda: _expr_zlcc("zl12"),
    "rsi1": lambda: _expr_rsi("rsi1"),
    "rsi2": lambda: _expr_rsi("rsi2"),
    "rsi3": lambda: _expr_rsi("rsi3"),
    "k":    lambda: _expr_kdj_kd("k"),
    "d":    lambda: _expr_kdj_kd("d"),
    "j":    _expr_kdj_j,
    "cci":  _expr_cci,
    "adtm": _expr_adtm,
    "vol":  _expr_vol,
    "mavol5":  lambda: _expr_vol_ma("mavol5"),
    "mavol35": lambda: _expr_vol_ma("mavol35"),
    "band_width": _expr_boll_band_width,
    "bb":        _expr_boll_bb,
    "dif":  lambda: _expr_macd_signal("dif"),
    "dea":  lambda: _expr_macd_signal("dea"),
    "macd": lambda: _expr_macd_signal("macd"),
}


class SingleEventEngine:
    """ACOS 2.1-5 Single Event Engine

    Converts 33 CS factor values into discrete state events.
    Output schema: date, code, factor_id, state_id, transition_id, intensity
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def compute_events(cs_df: pl.DataFrame) -> pl.DataFrame:
        """Compute single events from CS factor data.

        Args:
            cs_df: DataFrame with columns [symbol, date, ...factor_columns]

        Returns:
            DataFrame with schema [date, code, factor_id, state_id,
                                   transition_id, intensity]
        """
        logger.info(f"Computing single events from {len(cs_df):,} rows")

        available_factors = [f for f in _ORDERED_FACTORS if f in cs_df.columns]
        if not available_factors:
            logger.warning("No factor columns found in input DataFrame")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        # 1. Compute state + intensity for each factor
        all_exprs: List[pl.Expr] = []
        for factor in available_factors:
            builder = _EXPR_BUILDERS.get(factor)
            if builder is not None:
                all_exprs.extend(builder())

        if not all_exprs:
            logger.warning("No expression builders matched available factors")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        df_with_states = cs_df.with_columns(all_exprs)

        # 2. Melt into long format: one row per (date, code, factor)
        # Build id_cols and value_cols
        id_cols = ["date", "symbol"]
        state_cols = [f"{f}_state" for f in available_factors]
        intensity_cols = [f"{f}_intensity" for f in available_factors]

        # Melt states
        df_states = df_with_states.select(id_cols + state_cols).melt(
            id_vars=id_cols,
            value_vars=state_cols,
            variable_name="factor_name_tmp",
            value_name="state_idx",
        ).with_columns(
            pl.col("factor_name_tmp").str.replace("_state$", "").alias("factor_name"),
        ).drop("factor_name_tmp")

        # Melt intensities
        df_intensities = df_with_states.select(id_cols + intensity_cols).melt(
            id_vars=id_cols,
            value_vars=intensity_cols,
            variable_name="factor_name_tmp",
            value_name="intensity",
        ).with_columns(
            pl.col("factor_name_tmp").str.replace("_intensity$", "").alias("factor_name"),
        ).drop("factor_name_tmp")

        # Join on (date, symbol, factor_name)
        df_long = df_states.join(
            df_intensities,
            on=["date", "symbol", "factor_name"],
            how="inner",
        )

        # 3. Encode factor_id and state_id as uint8
        # factor_id = position in _ORDERED_FACTORS
        # state_id  = (factor_index << 4) | state_idx
        factor_id_map = {f: i for i, f in enumerate(_ORDERED_FACTORS)}

        # Build mapping DataFrame for factor_name → factor_id
        map_df = pl.DataFrame({
            "factor_name": list(factor_id_map.keys()),
            "factor_id": list(factor_id_map.values()),
        }).cast({"factor_id": pl.UInt8})

        df_long = df_long.join(map_df, on="factor_name", how="left")

        # Compute state_id = (factor_id << 4) | state_idx
        df_long = df_long.with_columns([
            ((pl.col("factor_id") * 16) + pl.col("state_idx").cast(pl.UInt8))
            .alias("state_id")
            .cast(pl.UInt8),
        ])

        # Compute transition_id: for now, 0 = no transition (will be filled
        # incrementally when previous state is known)
        df_long = df_long.with_columns([
            pl.lit(0, dtype=pl.UInt8).alias("transition_id"),
        ])

        # Clamp intensity to [0.0, 1.0]
        df_long = df_long.with_columns(
            pl.col("intensity").clip(0.0, 1.0).cast(pl.Float32)
        )

        # Rename symbol → code, select final columns
        result = df_long.select([
            pl.col("date"),
            pl.col("symbol").alias("code"),
            pl.col("factor_id"),
            pl.col("state_id"),
            pl.col("transition_id"),
            pl.col("intensity"),
        ]).sort(["date", "code", "factor_id"])

        logger.info(f"Produced {len(result):,} single event rows")
        return result

    @staticmethod
    def save_events(events_df: pl.DataFrame) -> None:
        """Save events to parquet, partitioned by year/month.

        Args:
            events_df: DataFrame with event schema
        """
        if len(events_df) == 0:
            logger.warning("No events to save")
            return

        # Add partition columns
        df = events_df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ])

        for (year, month), group in df.group_by(["year", "month"]):
            y = year if isinstance(year, int) else int(year)
            m = month if isinstance(month, int) else int(month)
            out_path = PathGuard.get_events_path(
                "single",
                f"year={y}/month={m:02d}/data.parquet",
            )
            PathGuard.ensure_dir(out_path.parent)
            PathGuard.write_parquet(
                group.drop(["year", "month"]),
                out_path,
                compression="zstd",
            )
            logger.info(f"Saved {len(group):,} events to {out_path}")

    @staticmethod
    def load_events(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pl.DataFrame:
        """Load events from parquet partitions.

        Args:
            start_date: Start date string (YYYY-MM-DD), inclusive
            end_date: End date string (YYYY-MM-DD), inclusive

        Returns:
            DataFrame with event schema
        """
        base = PathGuard.get_events_path("single")
        if not base.exists():
            logger.warning(f"Events path does not exist: {base}")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        # Collect all partition parquet files
        parquet_files = sorted(base.glob("**/data.parquet"))
        if not parquet_files:
            logger.warning("No event parquet files found")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        # Filter by year/month from path if date range specified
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
                # Rough filter by year/month
                if start_date:
                    sy, sm = int(start_date[:4]), int(start_date[5:7]) if len(start_date) > 7 else 1
                    if (y_val, m_val) < (sy, sm):
                        continue
                if end_date:
                    ey, em = int(end_date[:4]), int(end_date[5:7]) if len(end_date) > 7 else 12
                    if (y_val, m_val) > (ey, em):
                        continue
                filtered.append(pf)
            parquet_files = filtered

        if not parquet_files:
            logger.info("No event files in specified date range")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        dfs = [PathGuard.read_parquet(f) for f in parquet_files]
        result = pl.concat(dfs, how="diagonal_relaxed")

        # Fine-grained date filter
        if start_date:
            result = result.filter(pl.col("date") >= pl.lit(start_date).str.to_date())
        if end_date:
            result = result.filter(pl.col("date") <= pl.lit(end_date).str.to_date())

        logger.info(f"Loaded {len(result):,} events from {len(parquet_files)} partitions")
        return result

    @staticmethod
    def compute_events_incremental(last_date: Optional[str] = None) -> pl.DataFrame:
        """Incrementally compute events from CS data newer than last_date.

        Processes CS data month-by-month to avoid memory issues.

        Args:
            last_date: Last processed date (YYYY-MM-DD). If None, processes all.

        Returns:
            DataFrame with event schema
        """
        cs_base = PathGuard.get_cs_path("daily")
        if not cs_base.exists():
            logger.warning("CS daily path does not exist")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        # Find CS partitions to process
        parquet_files = sorted(cs_base.glob("**/data.parquet"))
        if not parquet_files:
            logger.warning("No CS daily parquet files found")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        # Filter partitions by date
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
                sy, sm = int(last_date[:4]), int(last_date[5:7]) if len(last_date) > 7 else 1
                if (y_val, m_val) >= (sy, sm):
                    filtered.append(pf)
            parquet_files = filtered

        if not parquet_files:
            logger.info("No new CS data to process")
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "factor_id": pl.UInt8,
                "state_id": pl.UInt8,
                "transition_id": pl.UInt8,
                "intensity": pl.Float32,
            })

        # Process month-by-month to avoid memory issues
        total_rows = 0
        for pf in parquet_files:
            cs_df = PathGuard.read_parquet(pf)

            # Fine-grained date filter
            if last_date:
                cs_df = cs_df.filter(pl.col("date") > pl.lit(last_date).str.to_date())

            if len(cs_df) == 0:
                continue

            # Compute events for this month
            events_df = SingleEventEngine.compute_events(cs_df)
            del cs_df

            if events_df.is_empty():
                continue

            # Save immediately (month partition)
            SingleEventEngine.save_events(events_df)
            total_rows += len(events_df)
            del events_df

        logger.info(f"Incremental computation complete: {total_rows:,} total events")

        # Return empty since we already saved per-month
        return pl.DataFrame(schema={
            "date": pl.Date,
            "code": pl.Utf8,
            "factor_id": pl.UInt8,
            "state_id": pl.UInt8,
            "transition_id": pl.UInt8,
            "intensity": pl.Float32,
        })

    @staticmethod
    def get_factor_states() -> Dict[str, List[str]]:
        """Return factor state definitions.

        Returns:
            Dict mapping factor name to list of state names
        """
        return dict(FACTOR_STATES)

    @staticmethod
    def stats() -> Dict:
        """Return statistics about stored events.

        Returns:
            Dict with stats
        """
        base = PathGuard.get_events_path("single")
        result: Dict = {
            "partition_count": 0,
            "total_records": 0,
            "factors": len(_ORDERED_FACTORS),
            "states_per_factor": {f: len(s) for f, s in FACTOR_STATES.items()},
        }

        if not base.exists():
            return result

        parquet_files = sorted(base.glob("**/data.parquet"))
        result["partition_count"] = len(parquet_files)

        total = 0
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(pf, columns=["date"])
                total += len(df)
            except Exception as e:
                logger.warning(f"Error reading {pf}: {e}")

        result["total_records"] = total
        return result
