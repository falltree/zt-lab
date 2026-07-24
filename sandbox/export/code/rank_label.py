import polars as pl
from core.logger import Logger

logger = Logger.get_logger("rank_label", "trainhub")


class RankLabel:

    def __init__(self, return_col: str = "future_return", ascending: bool = False):
        self.return_col = return_col
        self.ascending = ascending

    def build(self, df: pl.DataFrame, n_bins: int = 5) -> pl.DataFrame:
        label_col = _detect_best_label(df)
        if label_col is None:
            label_col = self.return_col

        if label_col not in df.columns:
            logger.warning(f"Label column not found: {label_col}")
            return df

        logger.info(f"Building rank labels, label_col: {label_col}")

        df = df.with_columns(
            pl.col(label_col)
            .rank(method="ordinal", descending=not self.ascending)
            .over("date")
            .alias("rank_label")
        )

        df = df.with_columns(
            (1 - pl.col("rank_label") / pl.col("rank_label").max().over("date"))
            .alias("rank_label_norm")
        )

        df = df.with_columns(
            pl.col(label_col)
            .qcut(n_bins, labels=[str(i) for i in range(n_bins)])
            .over("date")
            .cast(pl.Int32)
            .alias("rank_bin")
        )

        logger.info("Rank labels built")
        return df

    def build_with_bins(self, df: pl.DataFrame, n_bins: int = 5) -> pl.DataFrame:
        label_col = _detect_best_label(df)
        if label_col is None:
            label_col = self.return_col

        if label_col not in df.columns:
            logger.warning(f"Label column not found: {label_col}")
            return df

        df = df.with_columns(
            pl.col(label_col)
            .qcut(n_bins, labels=[str(i) for i in range(n_bins)])
            .over("date")
            .cast(pl.Int32)
            .alias("rank_bin")
        )

        return df

    def get_top_n(self, df: pl.DataFrame, n: int = 20) -> pl.DataFrame:
        if "rank_label" not in df.columns:
            df = self.build(df)

        return df.filter(pl.col("rank_label") <= n)


def _detect_best_label(df: pl.DataFrame) -> str:
    priority = [
        "label_rank_bin",
        "excess_return_5d",
        "excess_return",
        "future_return_5d",
        "future_return",
    ]
    for col in priority:
        if col in df.columns:
            return col
    return None
