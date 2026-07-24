import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("signal_engine", "trainhub")


class SignalGenerator:

    def generate_top_n(
        self,
        df: pl.DataFrame,
        n: int = 20,
        score_col: str = "score",
    ) -> pl.DataFrame:
        if df.is_empty():
            logger.warning("Empty DataFrame provided")
            return df

        topn = (
            df.sort(score_col, descending=True)
            .group_by("date")
            .head(n)
            .with_columns(pl.arange(1, n + 1).over("date").alias("rank"))
            .sort(["date", "rank"])
        )

        logger.info(f"Generated Top{n}: {len(topn)} records")
        return topn

    def save(self, df: pl.DataFrame, subdir: str = "latest", filename: str = "top20.parquet"):
        if df.is_empty():
            logger.warning("No data to save")
            return

        output_path = PathGuard.get_predictions_path(subdir, filename)
        PathGuard.write_parquet(df, output_path)
        logger.info(f"Saved signal to {output_path}")

    def load_latest(self, subdir: str = "latest", filename: str = "top20.parquet") -> pl.DataFrame:
        path = PathGuard.get_predictions_path(subdir, filename)
        if not PathGuard.exists(path):
            logger.warning(f"File not found: {path}")
            return pl.DataFrame()

        df = PathGuard.read_parquet(path)
        logger.info(f"Loaded signal: {len(df)} records from {path}")
        return df
