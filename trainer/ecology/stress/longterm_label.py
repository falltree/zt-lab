"""Long-term Label Builder - 从raw数据构建全历史标签。

用于Regime Stress Test和Cross-era Validation，
解决label_df仅覆盖2025-2026的问题。
"""
import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("longterm_label", "trainhub")


def build_longterm_label() -> pl.DataFrame:
    """从raw daily数据构建全历史标签。

    返回: DataFrame with columns [date, symbol, future_return_1d, excess_return_1d]
    覆盖2014~2026全历史。
    """
    raw_path = PathGuard.get_raw_path("daily")
    if not raw_path.exists():
        logger.warning("Raw daily path not found")
        return pl.DataFrame()

    year_dirs = sorted([d for d in raw_path.iterdir()
                        if d.is_dir() and d.name.startswith("year=")])
    if not year_dirs:
        return pl.DataFrame()

    dfs = []
    for year_dir in year_dirs:
        month_dirs = sorted([d for d in year_dir.iterdir()
                             if d.is_dir() and d.name.startswith("month=")])
        for month_dir in month_dirs:
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                try:
                    part = PathGuard.read_parquet(data_file, hive_partitioning=False)
                    if "close" in part.columns and "symbol" in part.columns and "date" in part.columns:
                        dfs.append(part.select(["date", "symbol", "close"]))
                except Exception:
                    continue

    if not dfs:
        return pl.DataFrame()

    df = pl.concat(dfs)
    del dfs

    df = df.sort(["symbol", "date"])
    df = df.filter(pl.col("close") > 0)

    df = df.with_columns(
        pl.col("close").shift(-1).over("symbol").alias("next_close")
    )
    df = df.filter(pl.col("next_close").is_not_null() & (pl.col("next_close") > 0))

    df = df.with_columns(
        ((pl.col("next_close") / pl.col("close") - 1.0)).alias("future_return_1d")
    )
    df = df.filter(
        pl.col("future_return_1d").is_not_null()
        & (pl.col("future_return_1d").abs() < 0.2)
    )

    market_ret = (df
                  .group_by("date")
                  .agg(pl.col("future_return_1d").mean().alias("market_ret_1d")))

    df = df.join(market_ret, on="date", how="left")
    df = df.with_columns(
        (pl.col("future_return_1d") - pl.col("market_ret_1d")).alias("excess_return_1d")
    )

    result = df.select(["date", "symbol", "future_return_1d", "excess_return_1d"])

    n_dates = result["date"].n_unique()
    date_range = (str(result["date"].min()), str(result["date"].max()))
    logger.info(f"Long-term label built: {result.shape[0]} rows, {n_dates} dates, {date_range[0]}~{date_range[1]}")

    return result
