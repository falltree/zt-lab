import polars as pl
from pathlib import Path
from typing import Optional, List, Dict
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("loader", "trainhub")

REGISTERED_FACTORS = [
    "pdi", "mdi", "adx",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3",
    "k", "d", "j",
    "vol", "mavol5", "mavol35",
    "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd",
    "cci",
]

M60_AVAILABLE_SINCE = "2022-01-01"

M60_FEATURE_PREFIXES = ("m60_",)


def get_factor_columns() -> List[str]:
    return list(REGISTERED_FACTORS)


def get_feature_availability(feature_cols: List[str]) -> Dict[str, str]:
    availability = {}
    for col in feature_cols:
        if col.startswith(M60_FEATURE_PREFIXES):
            availability[col] = M60_AVAILABLE_SINCE
        else:
            availability[col] = "2014-01-01"
    return availability


def classify_features_by_availability(feature_cols: List[str]) -> Dict[str, List[str]]:
    daily_features = []
    m60_features = []
    for col in feature_cols:
        if col.startswith(M60_FEATURE_PREFIXES):
            m60_features.append(col)
        else:
            daily_features.append(col)
    return {
        "daily": daily_features,
        "m60": m60_features,
        "daily_only": daily_features,
        "hybrid": daily_features + m60_features,
    }


def load_cs(freq: str, start_date: str = None, end_date: str = None, n_years: int = None) -> Optional[pl.DataFrame]:
    base_path = PathGuard.get_cs_path(freq)
    if not base_path.exists():
        logger.error(f"CS path not found: {base_path}")
        return None

    year_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("year=")])
    if not year_dirs:
        logger.error(f"No year partitions found in {base_path}")
        return None

    if n_years is not None:
        year_dirs = year_dirs[-n_years:]
    elif start_date is not None:
        start_year = int(start_date[:4])
        year_dirs = [d for d in year_dirs if int(d.name.split("=")[1]) >= start_year]

    if end_date is not None:
        end_year = int(end_date[:4])
        year_dirs = [d for d in year_dirs if int(d.name.split("=")[1]) <= end_year]

    dfs = []
    for year_dir in year_dirs:
        month_dirs = sorted([d for d in year_dir.iterdir() if d.is_dir() and d.name.startswith("month=")])
        for month_dir in month_dirs:
            data_file = month_dir / "data.parquet"
            if not data_file.exists():
                continue
            try:
                part_df = PathGuard.read_parquet(data_file, hive_partitioning=False)
                dfs.append(part_df)
            except Exception as e:
                logger.warning(f"Failed to load {data_file}: {e}")
                continue

    if not dfs:
        logger.error(f"No data loaded from {base_path}")
        return None

    df = pl.concat(dfs)
    df = _clean_columns(df)

    if start_date is not None or end_date is not None:
        df = df.sort("date")
        if start_date is not None:
            from datetime import date as date_type
            sd = date_type.fromisoformat(start_date) if isinstance(start_date, str) else start_date
            df = df.filter(pl.col("date") >= sd)
        if end_date is not None:
            from datetime import date as date_type
            ed = date_type.fromisoformat(end_date) if isinstance(end_date, str) else end_date
            df = df.filter(pl.col("date") <= ed)

    logger.info(f"Loaded {freq} CS: {len(df)} records")
    return df


def load_cs_latest(freq: str, n_days: int = 60) -> Optional[pl.DataFrame]:
    """加载最新N个交易日的CS数据。
    对于min60数据，自动做日线特征聚合（mean/last/max/std/trend/cross/microstructure）。
    """
    base_path = PathGuard.get_cs_path(freq)
    if not base_path.exists():
        return None

    year_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("year=")])
    if not year_dirs:
        return None

    recent_years = year_dirs[-2:]

    dfs = []
    for year_dir in recent_years:
        month_dirs = sorted([d for d in year_dir.iterdir() if d.is_dir() and d.name.startswith("month=")])
        for month_dir in month_dirs:
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    part = PathGuard.read_parquet(data_file, hive_partitioning=False)
                    dfs.append(part)
                except Exception:
                    continue

    if not dfs:
        return None

    df = pl.concat(dfs)
    df = _clean_columns(df)

    # min60数据：做日线特征聚合，而非简单转datetime→date
    if freq == "min60":
        # 先提取date列用于过滤
        time_col = "datetime" if "datetime" in df.columns else "date"
        if time_col == "datetime" and "date" not in df.columns:
            df = df.with_columns(pl.col("datetime").dt.date().cast(pl.Date).alias("date"))

        # 过滤最新N个交易日
        dates = df.get_column("date").unique().sort()
        latest_dates = dates.tail(n_days).to_list()
        df = df.filter(pl.col("date").is_in(latest_dates))

        # 执行日线特征聚合：mean/last/max/std/trend/cross/microstructure
        logger.info(f"  Aggregating min60 → daily features ({len(df)} intraday records)...")
        df = aggregate_min60_to_daily(df)
        if df is not None and not df.is_empty():
            df = build_microstructure_features(df)
        logger.info(f"  Min60 aggregated: {len(df)} daily rows, {len(df.columns)} columns")
        return df

    # daily数据：直接过滤
    dates = df.get_column("date").unique().sort()
    latest_dates = dates.tail(n_days).to_list()
    df = df.filter(pl.col("date").is_in(latest_dates))

    logger.info(f"Loaded latest {n_days} days of {freq} CS: {len(df)} records")
    return df


def aggregate_min60_to_daily(min60_df: pl.DataFrame) -> pl.DataFrame:
    factor_cols = [c for c in min60_df.columns if c in REGISTERED_FACTORS]
    if not factor_cols:
        logger.warning("No registered factor columns found in min60 data")
        return pl.DataFrame()

    df = min60_df.clone()
    if "date" in df.columns and df["date"].dtype != pl.Date:
        df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))

    CROSS_PAIRS = [("k", "d"), ("dif", "dea"), ("pdi", "mdi")]

    agg_exprs = []
    for col in factor_cols:
        agg_exprs.extend([
            pl.col(col).mean().alias(f"m60_{col}_mean"),
            pl.col(col).last().alias(f"m60_{col}_last"),
            pl.col(col).max().alias(f"m60_{col}_max"),
            pl.col(col).std().alias(f"m60_{col}_std"),
            (pl.col(col).last() - pl.col(col).first()).alias(f"m60_{col}_trend"),
        ])

    for fast, slow in CROSS_PAIRS:
        if fast in factor_cols and slow in factor_cols:
            agg_exprs.append(
                ((pl.col(fast) > pl.col(slow)).cast(pl.Int32).sum()).alias(f"m60_{fast}_{slow}_cross")
            )

    if "close" in df.columns:
        agg_exprs.extend(_microstructure_agg_exprs(df))

    # min60 CS数据时间列是datetime，需提取date用于按日聚合
    time_col = "datetime" if "datetime" in df.columns else "date"
    if time_col == "datetime" and "date" not in df.columns:
        df = df.with_columns(pl.col("datetime").dt.date().cast(pl.Date).alias("date"))

    result = df.group_by(["symbol", "date"]).agg(agg_exprs)
    logger.info(f"Aggregated min60 to daily: {len(result)} rows, {len(result.columns)} columns")
    return result


def _microstructure_agg_exprs(df: pl.DataFrame) -> list:
    exprs = []

    exprs.append(
        pl.col("close").last().alias("_m60_close_last")
    )
    exprs.append(
        pl.col("close").first().alias("_m60_close_first")
    )
    exprs.append(
        pl.col("close").max().alias("_m60_high")
    )
    exprs.append(
        pl.col("close").min().alias("_m60_low")
    )
    exprs.append(
        pl.len().alias("_m60_n_bars")
    )

    if "vol" in df.columns:
        exprs.append(pl.col("vol").sum().alias("_m60_vol_total"))
        exprs.append(pl.col("vol").last().alias("_m60_vol_last"))
        exprs.append(pl.col("vol").first().alias("_m60_vol_first"))

    n_bars_expr = pl.len()
    if "close" in df.columns:
        last_2_idx = pl.len() - 2
        last_4_idx = pl.len() - 4

        exprs.append(
            pl.col("close").slice(pl.len() - 2, 2).mean().alias("_m60_close_last2_mean")
        )
        exprs.append(
            pl.col("close").slice(0, 2).mean().alias("_m60_close_first2_mean")
        )
        exprs.append(
            pl.col("close").slice(pl.len() - 4, 4).mean().alias("_m60_close_last4_mean")
        )
        exprs.append(
            pl.col("close").slice(0, 4).mean().alias("_m60_close_first4_mean")
        )

        exprs.append(
            pl.when(pl.col("close").last() > pl.col("close").first())
            .then(pl.col("close").diff().filter(pl.col("close").diff() > 0).sum())
            .otherwise(pl.lit(0.0))
            .alias("_m60_upward_move")
        )
        exprs.append(
            pl.when(pl.col("close").last() < pl.col("close").first())
            .then(pl.col("close").diff().filter(pl.col("close").diff() < 0).sum())
            .otherwise(pl.lit(0.0))
            .alias("_m60_downward_move")
        )

        exprs.append(
            pl.col("close").std().alias("_m60_close_std")
        )

        exprs.append(
            (pl.col("close").arg_max() - pl.col("close").arg_min()).alias("_m60_high_low_bar_dist")
        )
        exprs.append(
            pl.col("close").arg_max().alias("_m60_high_bar_idx")
        )
        exprs.append(
            pl.col("close").arg_min().alias("_m60_low_bar_idx")
        )

    if "vol" in df.columns:
        exprs.append(
            pl.col("vol").slice(pl.len() - 2, 2).sum().alias("_m60_vol_last2")
        )
        exprs.append(
            pl.col("vol").slice(0, 2).sum().alias("_m60_vol_first2")
        )
        exprs.append(
            pl.col("vol").slice(pl.len() - 4, 4).sum().alias("_m60_vol_last4")
        )
        exprs.append(
            pl.col("vol").slice(0, 4).sum().alias("_m60_vol_first4")
        )
        n_bars = pl.len()
        mid_start = pl.len() // 2 - 1
        exprs.append(
            pl.col("vol").slice(mid_start, 2).sum().alias("_m60_vol_mid2")
        )
        exprs.append(
            pl.col("vol").std().alias("_m60_vol_std")
        )

    return exprs


def build_microstructure_features(min60_daily_agg: pl.DataFrame) -> pl.DataFrame:
    df = min60_daily_agg.clone()

    has_close = all(c in df.columns for c in ["_m60_close_last", "_m60_close_first", "_m60_high", "_m60_low"])
    has_vol = all(c in df.columns for c in ["_m60_vol_total", "_m60_vol_last", "_m60_vol_first"])

    if not has_close:
        return df

    micro_exprs = []

    intraday_range = (pl.col("_m60_high") - pl.col("_m60_low")) / (pl.col("_m60_low") + 1e-10)
    micro_exprs.append(intraday_range.alias("m60_micro_range"))

    close_position = (pl.col("_m60_close_last") - pl.col("_m60_low")) / (pl.col("_m60_high") - pl.col("_m60_low") + 1e-10)
    micro_exprs.append(close_position.alias("m60_micro_close_position"))

    micro_exprs.append(
        pl.when(pl.col("_m60_high") > pl.col("_m60_low"))
        .then((pl.col("_m60_high") - pl.col("_m60_close_last")) / (pl.col("_m60_high") - pl.col("_m60_low")))
        .otherwise(pl.lit(0.5))
        .alias("m60_micro_upper_wick")
    )

    micro_exprs.append(
        pl.when(pl.col("_m60_high") > pl.col("_m60_low"))
        .then((pl.col("_m60_close_last") - pl.col("_m60_low")) / (pl.col("_m60_high") - pl.col("_m60_low")))
        .otherwise(pl.lit(0.5))
        .alias("m60_micro_lower_wick")
    )

    micro_exprs.append(
        (pl.col("_m60_close_last") - pl.col("_m60_close_first"))
        .alias("m60_micro_intraday_return")
    )

    micro_exprs.append(
        pl.when(pl.col("_m60_close_last") > pl.col("_m60_close_first"))
        .then(pl.lit(1))
        .otherwise(pl.lit(0))
        .alias("m60_micro_direction")
        .cast(pl.Int8)
    )

    if has_vol:
        micro_exprs.append(
            (pl.col("_m60_vol_last") / (pl.col("_m60_vol_total") / (pl.col("_m60_n_bars") + 1e-10) + 1e-10))
            .alias("m60_micro_close_concentration")
        )

        micro_exprs.append(
            pl.when(pl.col("_m60_vol_total") > 0)
            .then(pl.col("_m60_vol_last") / pl.col("_m60_vol_total"))
            .otherwise(pl.lit(0.25))
            .alias("m60_micro_close_volume_ratio")
        )

        micro_exprs.append(
            (pl.col("_m60_vol_last") / (pl.col("_m60_vol_first") + 1e-10))
            .alias("m60_micro_volume_acceleration")
        )

        vol_mean = pl.col("_m60_vol_total") / (pl.col("_m60_n_bars") + 1e-10)
        micro_exprs.append(
            pl.when(vol_mean > 0)
            .then(pl.col("_m60_vol_last") / vol_mean)
            .otherwise(pl.lit(1.0))
            .alias("m60_micro_late_volume_strength")
        )

    if all(c in df.columns for c in ["_m60_close_last2_mean", "_m60_close_first2_mean"]):
        micro_exprs.append(
            ((pl.col("_m60_close_last2_mean") - pl.col("_m60_close_first2_mean")) / (pl.col("_m60_close_first2_mean") + 1e-10))
            .alias("m60_late_strength")
        )

    if all(c in df.columns for c in ["_m60_close_last4_mean", "_m60_close_first4_mean"]):
        micro_exprs.append(
            ((pl.col("_m60_close_last4_mean") - pl.col("_m60_close_first4_mean")) / (pl.col("_m60_close_first4_mean") + 1e-10))
            .alias("m60_late_strength_4bar")
        )

    if all(c in df.columns for c in ["_m60_vol_last2", "_m60_vol_first2", "_m60_vol_mid2"]):
        micro_exprs.append(
            pl.when(pl.col("_m60_vol_mid2") > 0)
            .then(pl.col("_m60_vol_last2") / (pl.col("_m60_vol_mid2") + 1e-10))
            .otherwise(pl.lit(1.0))
            .alias("m60_afternoon_return_flow")
        )

    if all(c in df.columns for c in ["_m60_close_first2_mean", "_m60_close_first4_mean", "_m60_high"]):
        micro_exprs.append(
            pl.when(pl.col("_m60_close_first2_mean") > pl.col("_m60_close_first4_mean"))
            .then(
                (pl.col("_m60_high") - pl.col("_m60_close_last")) / (pl.col("_m60_high") - pl.col("_m60_low") + 1e-10)
            )
            .otherwise(pl.lit(0.0))
            .alias("m60_open_surge_pullback")
        )
        micro_exprs.append(
            pl.when(pl.col("_m60_close_first2_mean") > pl.col("_m60_close_first4_mean"))
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .alias("m60_open_surge_flag")
            .cast(pl.Int8)
        )

    if "_m60_close_std" in df.columns:
        micro_exprs.append(
            pl.when(pl.col("_m60_high") > pl.col("_m60_low"))
            .then(pl.col("_m60_close_std") / (pl.col("_m60_high") - pl.col("_m60_low") + 1e-10))
            .otherwise(pl.lit(0.0))
            .alias("m60_volatility_compression")
        )

    if all(c in df.columns for c in ["_m60_close_last2_mean", "_m60_close_last4_mean"]):
        micro_exprs.append(
            pl.when(pl.col("_m60_close_last2_mean") > pl.col("_m60_close_last4_mean"))
            .then(pl.lit(1))
            .when(pl.col("_m60_close_last2_mean") < pl.col("_m60_close_last4_mean"))
            .then(pl.lit(-1))
            .otherwise(pl.lit(0))
            .alias("m60_trend_persistence")
            .cast(pl.Int8)
        )

    if all(c in df.columns for c in ["_m60_close_first2_mean", "_m60_close_last2_mean"]):
        micro_exprs.append(
            pl.when(
                (pl.col("_m60_close_first2_mean") > pl.col("_m60_close_first4_mean")) &
                (pl.col("_m60_close_last2_mean") < pl.col("_m60_close_last4_mean"))
            )
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .alias("m60_intraday_reversal")
            .cast(pl.Int8)
        )

    if all(c in df.columns for c in ["_m60_vol_last2", "_m60_vol_first2"]) and has_vol:
        micro_exprs.append(
            pl.when(
                (pl.col("_m60_close_last") < pl.col("_m60_close_first")) &
                (pl.col("_m60_vol_last2") > pl.col("_m60_vol_first2"))
            )
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .alias("m60_volume_price_divergence")
            .cast(pl.Int8)
        )

    if all(c in df.columns for c in ["_m60_high_bar_idx", "_m60_low_bar_idx", "_m60_n_bars"]):
        micro_exprs.append(
            (pl.col("_m60_high_bar_idx") / (pl.col("_m60_n_bars") + 1e-10))
            .alias("m60_high_timing")
        )
        micro_exprs.append(
            (pl.col("_m60_low_bar_idx") / (pl.col("_m60_n_bars") + 1e-10))
            .alias("m60_low_timing")
        )

    if all(c in df.columns for c in ["_m60_vol_last4", "_m60_vol_first4"]) and has_vol:
        micro_exprs.append(
            (pl.col("_m60_vol_last4") / (pl.col("_m60_vol_first4") + 1e-10))
            .alias("m60_volume_skew")
        )

    df = df.with_columns(micro_exprs)

    drop_raw = [c for c in df.columns if c.startswith("_m60_")]
    df = df.drop(drop_raw)

    micro_cols = [c for c in df.columns if c.startswith("m60_micro_") or c.startswith("m60_late_") or
                  c.startswith("m60_afternoon_") or c.startswith("m60_open_") or
                  c.startswith("m60_volatility_") or c.startswith("m60_trend_") or
                  c.startswith("m60_intraday_") or c.startswith("m60_volume_") or
                  c.startswith("m60_high_") or c.startswith("m60_low_")]
    logger.info(f"  Microstructure features: {len(micro_cols)}")

    return df


def aggregate_min60_yearly() -> Optional[pl.DataFrame]:
    base_path = PathGuard.get_cs_path("min60")
    if not base_path.exists():
        return None

    year_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("year=")])
    if not year_dirs:
        return None

    all_agg = []
    for year_dir in year_dirs:
        year_val = year_dir.name
        logger.info(f"  Aggregating min60 for {year_val}...")

        month_dirs = sorted([d for d in year_dir.iterdir() if d.is_dir() and d.name.startswith("month=")])
        year_parts = []
        for month_dir in month_dirs:
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    part = PathGuard.read_parquet(data_file, hive_partitioning=False)
                    year_parts.append(part)
                except Exception:
                    continue

        if not year_parts:
            continue

        year_df = pl.concat(year_parts)
        del year_parts
        import gc
        gc.collect()

        year_agg = aggregate_min60_to_daily(year_df)
        year_agg = build_microstructure_features(year_agg)
        del year_df
        gc.collect()

        if not year_agg.is_empty():
            all_agg.append(year_agg)

        del year_agg
        gc.collect()

    if not all_agg:
        return None

    result = pl.concat(all_agg)
    logger.info(f"  Yearly aggregation total: {len(result)} rows, {len(result.columns)} columns")
    return result


def build_training_table(daily_cs: pl.DataFrame, min60_agg: pl.DataFrame = None) -> pl.DataFrame:
    df = daily_cs.clone()

    if "symbol" not in df.columns:
        logger.error("daily_cs must contain 'symbol' column")
        return df

    if min60_agg is not None and not min60_agg.is_empty():
        df = df.join(min60_agg, on=["symbol", "date"], how="left")
        logger.info(f"Joined min60 agg: {len(df.columns)} columns")

    if "close" not in df.columns:
        start_date = str(df["date"].min()) if "date" in df.columns else None
        end_date = str(df["date"].max()) if "date" in df.columns else None
        close_df = _load_close_from_raw(start_date=start_date, end_date=end_date)
        if close_df is not None:
            df = df.join(close_df, on=["symbol", "date"], how="left")
            df = df.sort(["symbol", "date"])
        else:
            logger.warning("Could not load close prices")
    else:
        df = df.sort(["symbol", "date"])

    logger.info(f"Built training table: {len(df)} rows, {len(df.columns)} columns")
    return df


def build_dual_phase_training_table(
    daily_cs: pl.DataFrame,
    min60_agg: pl.DataFrame = None,
) -> Dict[str, pl.DataFrame]:
    df = daily_cs.clone()

    if "symbol" not in df.columns:
        logger.error("daily_cs must contain 'symbol' column")
        return {"daily": df, "hybrid": df}

    close_df = _load_close_from_raw()
    if close_df is not None:
        df = df.join(close_df, on=["symbol", "date"], how="left")
        df = df.sort(["symbol", "date"])

    daily_table = df.clone()
    logger.info(f"  Daily table (2014~): {len(daily_table):,} rows, {len(daily_table.columns)} columns")

    hybrid_table = df.clone()
    if min60_agg is not None and not min60_agg.is_empty():
        hybrid_table = hybrid_table.join(min60_agg, on=["symbol", "date"], how="left")
        m60_cols = [c for c in hybrid_table.columns if c.startswith("m60_")]
        logger.info(f"  Hybrid table (2022~): {len(hybrid_table):,} rows, {len(m60_cols)} m60 columns")

    return {
        "daily": daily_table,
        "hybrid": hybrid_table,
    }


def _load_close_from_raw(n_years: int = None, start_date: str = None, end_date: str = None) -> Optional[pl.DataFrame]:
    raw_path = PathGuard.get_raw_path("daily")
    if not raw_path.exists():
        return None
    year_dirs = sorted([d for d in raw_path.iterdir() if d.is_dir() and d.name.startswith("year=")])
    if not year_dirs:
        return None
    if n_years is not None:
        year_dirs = year_dirs[-n_years:]
    elif start_date is not None:
        start_year = int(start_date[:4])
        year_dirs = [d for d in year_dirs if int(d.name.split("=")[1]) >= start_year]
    dfs = []
    for year_dir in year_dirs:
        month_dirs = sorted([d for d in year_dir.iterdir() if d.is_dir() and d.name.startswith("month=")])
        for month_dir in month_dirs:
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    part = PathGuard.read_parquet(data_file, hive_partitioning=False)
                    part = part.select(["symbol", "date", "close"])
                    dfs.append(part)
                except Exception:
                    continue
    if not dfs:
        return None
    df = pl.concat(dfs)
    if start_date is not None:
        from datetime import date as date_type
        sd = date_type.fromisoformat(start_date) if isinstance(start_date, str) else start_date
        df = df.filter(pl.col("date") >= sd)
    if end_date is not None:
        from datetime import date as date_type
        ed = date_type.fromisoformat(end_date) if isinstance(end_date, str) else end_date
        df = df.filter(pl.col("date") <= ed)
    return df


def _clean_columns(df: pl.DataFrame) -> pl.DataFrame:
    drop_cols = [c for c in df.columns if c in {"__index_level_0__", "year", "month"}]
    if drop_cols:
        df = df.drop(drop_cols)
    return df
