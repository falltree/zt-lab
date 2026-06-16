import gc
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.loader import REGISTERED_FACTORS

logger = Logger.get_logger("feature_derivation", "trainhub")

REGISTERED_FACTORS_LIST = list(REGISTERED_FACTORS)


class FeatureDerivation:

    def __init__(self):
        self.derived_groups: Dict[str, List[str]] = {}

    def derive_rank_features(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            name = f"{col}_rank"
            exprs.append(
                pl.col(col).rank(method="average").over("date").alias(name)
            )
            cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["rank"] = cols
        return df

    def derive_zscore_features(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            name = f"{col}_zscore"
            exprs.append(
                ((pl.col(col) - pl.col(col).mean().over("date")) /
                 (pl.col(col).std().over("date") + 1e-10)).alias(name)
            )
            cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["zscore"] = cols
        return df

    def derive_industry_rank_features(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        if "industry_code" not in df.columns:
            logger.info("  industry_code not found, skipping industry_rank features")
            return df
        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            name = f"{col}_industry_rank"
            exprs.append(
                pl.col(col).rank(method="average").over(["date", "industry_code"]).alias(name)
            )
            cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["industry_rank"] = cols
        return df

    def derive_concept_rank_features(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        if "primary_concept" not in df.columns:
            logger.info("  primary_concept not found, skipping concept_rank features")
            return df
        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            name = f"{col}_concept_rank"
            exprs.append(
                pl.col(col).rank(method="average").over(["date", "primary_concept"]).alias(name)
            )
            cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["concept_rank"] = cols
        return df

    def derive_slope_features(self, df: pl.DataFrame, factor_cols: List[str], windows: List[int] = None) -> pl.DataFrame:
        windows = windows or [5, 10]
        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            for w in windows:
                name = f"{col}_slope_{w}"
                exprs.append(
                    (pl.col(col) - pl.col(col).shift(w).over("symbol")).alias(name)
                )
                cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["slope"] = cols
        return df

    def derive_acceleration_features(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            slope5_name = f"{col}_slope_5"
            if slope5_name not in df.columns:
                continue
            name = f"{col}_acceleration"
            exprs.append(
                (pl.col(slope5_name) - pl.col(slope5_name).shift(5).over("symbol")).alias(name)
            )
            cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["acceleration"] = cols
        return df

    def derive_percentile_features(self, df: pl.DataFrame, factor_cols: List[str], window: int = 120) -> pl.DataFrame:
        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            name = f"{col}_percentile"
            exprs.append(
                pl.col(col).rolling_mean(window_size=window).over("symbol").alias(name)
            )
            cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["percentile"] = cols
        return df

    def derive_context_interactions(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        context_cols = {}
        for ctx in ["industry_strength", "theme_heat", "index_trend"]:
            if ctx in df.columns:
                context_cols[ctx] = ctx

        if not context_cols:
            logger.info("  No context columns found, skipping context interaction features")
            return df

        exprs = []
        cols = []
        for col in factor_cols:
            if col not in df.columns:
                continue
            for ctx_name, ctx_col in context_cols.items():
                name = f"{col}_x_{ctx_name}"
                exprs.append(
                    (pl.col(col) * pl.col(ctx_col)).alias(name)
                )
                cols.append(name)
        if exprs:
            df = df.with_columns(exprs)
        self.derived_groups["context_interactions"] = cols
        return df

    def derive_all(self, df: pl.DataFrame, factor_cols: List[str] = None) -> pl.DataFrame:
        factor_cols = factor_cols or REGISTERED_FACTORS_LIST
        available = [c for c in factor_cols if c in df.columns]
        logger.info(f"  Deriving features from {len(available)} factors...")

        df = self.derive_rank_features(df, available)
        gc.collect()
        df = self.derive_zscore_features(df, available)
        gc.collect()
        df = self.derive_industry_rank_features(df, available)
        gc.collect()
        df = self.derive_concept_rank_features(df, available)
        gc.collect()
        df = self.derive_slope_features(df, available)
        gc.collect()
        df = self.derive_acceleration_features(df, available)
        gc.collect()
        df = self.derive_percentile_features(df, available)
        gc.collect()
        df = self.derive_context_interactions(df, available)
        gc.collect()

        total = sum(len(v) for v in self.derived_groups.values())
        logger.info(f"  Derived {total} features in {len(self.derived_groups)} groups")
        for g, cols in self.derived_groups.items():
            logger.info(f"    {g}: {len(cols)} features")

        return df

    def get_all_derived_cols(self) -> List[str]:
        all_cols = []
        for cols in self.derived_groups.values():
            all_cols.extend(cols)
        return all_cols

    def get_derived_groups(self) -> Dict[str, List[str]]:
        return dict(self.derived_groups)
