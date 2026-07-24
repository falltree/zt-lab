import gc
import polars as pl
from typing import List
from core.logger import Logger

logger = Logger.get_logger("feature_normalization", "trainhub")


class FeatureNormalization:

    def normalize(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        method: str = "cs_zscore",
    ) -> pl.DataFrame:
        if "date" not in df.columns:
            logger.error("DataFrame must contain 'date' column for cross-sectional normalization")
            return df

        valid_cols = [c for c in feature_cols if c in df.columns]
        if not valid_cols:
            return df

        if method == "cs_zscore":
            df = self._cs_zscore(df, valid_cols)
        elif method == "cs_rank":
            df = self._cs_rank(df, valid_cols)
        elif method == "cs_winsorize_zscore":
            df = self._cs_winsorize_zscore(df, valid_cols)
        else:
            logger.warning(f"Unknown normalization method: {method}")

        return df

    def _cs_zscore(self, df: pl.DataFrame, cols: List[str]) -> pl.DataFrame:
        exprs = []
        for col in cols:
            mean = pl.col(col).mean().over("date")
            std = pl.col(col).std().over("date")
            exprs.append(
                ((pl.col(col) - mean) / (std + 1e-10)).alias(col)
            )
        df = df.with_columns(exprs)
        logger.info(f"Applied cross-sectional zscore to {len(cols)} columns")
        return df

    def _cs_rank(self, df: pl.DataFrame, cols: List[str]) -> pl.DataFrame:
        exprs = []
        for col in cols:
            exprs.append(
                (pl.col(col).rank(method="average").over("date")
                 / pl.col(col).count().over("date")).alias(col)
            )
        df = df.with_columns(exprs)
        logger.info(f"Applied cross-sectional rank to {len(cols)} columns")
        return df

    def _cs_winsorize_zscore(self, df: pl.DataFrame, cols: List[str]) -> pl.DataFrame:
        exprs = []
        for col in cols:
            q01 = pl.col(col).quantile(0.01).over("date")
            q99 = pl.col(col).quantile(0.99).over("date")
            clipped = pl.col(col).clip(q01, q99)
            mean = clipped.mean().over("date")
            std = clipped.std().over("date")
            exprs.append(
                ((clipped - mean) / (std + 1e-10)).alias(col)
            )
        df = df.with_columns(exprs)
        logger.info(f"Applied cross-sectional winsorize+zscore to {len(cols)} columns")
        return df

    def normalize_chunked(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        method: str = "cs_winsorize_zscore",
    ) -> pl.DataFrame:
        if "date" not in df.columns:
            logger.error("DataFrame must contain 'date' column")
            return df

        valid_cols = [c for c in feature_cols if c in df.columns]
        if not valid_cols:
            return df

        df = df.with_columns(
            pl.col("date").cast(pl.Utf8).str.slice(0, 7).alias("_ym")
        )
        unique_ym = sorted(df["_ym"].unique().to_list())
        logger.info(f"  Normalizing {len(valid_cols)} features by month ({len(unique_ym)} months)...")

        chunk_dfs = []
        for i, ym in enumerate(unique_ym):
            chunk = df.filter(pl.col("_ym") == ym).drop("_ym")
            if method == "cs_winsorize_zscore":
                chunk = self._cs_winsorize_zscore(chunk, valid_cols)
            elif method == "cs_zscore":
                chunk = self._cs_zscore(chunk, valid_cols)
            elif method == "cs_rank":
                chunk = self._cs_rank(chunk, valid_cols)
            chunk_dfs.append(chunk)
            del chunk

            if (i + 1) % 12 == 0 or i == len(unique_ym) - 1:
                logger.info(f"    Normalized {i + 1}/{len(unique_ym)} months")
                gc.collect()

        result = pl.concat(chunk_dfs)
        del chunk_dfs
        gc.collect()
        return result
