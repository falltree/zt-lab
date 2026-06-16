import polars as pl
from typing import List
from core.logger import Logger
from trainer.loader import REGISTERED_FACTORS

logger = Logger.get_logger("cross_sectional_features", "trainhub")


class CrossSectionalFeatures:

    def build(self, df: pl.DataFrame, factor_cols: List[str] = None) -> pl.DataFrame:
        if factor_cols is None:
            factor_cols = [c for c in REGISTERED_FACTORS if c in df.columns]

        if not factor_cols:
            logger.warning("No factor columns found for cross-sectional features")
            return df

        if "date" not in df.columns:
            logger.error("DataFrame must contain 'date' column")
            return df

        exprs = []
        for col in factor_cols:
            exprs.extend(self._build_cs_exprs(col))

        if exprs:
            df = df.with_columns(exprs)
            logger.info(f"Generated {len(exprs)} cross-sectional features for {len(factor_cols)} factors")

        return df

    def _build_cs_exprs(self, col: str) -> List[pl.Expr]:
        exprs = []

        exprs.append(
            pl.col(col)
            .rank(method="average", descending=False)
            .over("date")
            .alias(f"cs_{col}_rank")
        )

        exprs.append(
            (pl.col(col).rank(method="average").over("date")
             / pl.col(col).count().over("date"))
            .alias(f"cs_{col}_pctrank")
        )

        date_mean = pl.col(col).mean().over("date")
        date_std = pl.col(col).std().over("date")
        exprs.append(
            ((pl.col(col) - date_mean) / (date_std + 1e-10))
            .alias(f"cs_{col}_zscore")
        )

        exprs.append(
            ((pl.col(col).rank(method="average").over("date") * 10)
             / (pl.col(col).count().over("date") + 1e-10))
            .cast(pl.Int8)
            .clip(0, 9)
            .alias(f"cs_{col}_decile")
        )

        return exprs

    def get_cs_columns(self, factor_cols: List[str] = None) -> List[str]:
        if factor_cols is None:
            factor_cols = list(REGISTERED_FACTORS)

        cols = []
        for col in factor_cols:
            cols.extend([
                f"cs_{col}_rank",
                f"cs_{col}_pctrank",
                f"cs_{col}_zscore",
                f"cs_{col}_decile",
            ])
        return cols
