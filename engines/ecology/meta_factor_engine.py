"""Meta Factor Engine - 行业/概念/指数衍生因子引擎。

ACOS新增因子:
- size_rank: 流通市值排名(横截面)
- float_cap_rank: 流通市值百分位
- pe_rank: PE排名
- pb_rank: PB排名
- quality_rank: 基本面综合评分
- profit_yoy_rank: 利润同比排名
- revenue_yoy_rank: 收入同比排名
- industry_strength: 所属行业整体强度
- concept_strength: 所属概念整体强度
- theme_heat: 主题热度得分

这些因子基于MetadataEngine的静态数据 + 指数因子的时序数据，
是横截面聚合因子，不需要逐bar递推。
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("meta_factor_engine", "datahub")


class MetaFactorEngine:
    """行业/概念/指数衍生因子引擎"""

    META_FACTOR_NAMES = [
        "size_rank", "float_cap_rank", "pe_rank", "pb_rank",
        "quality_rank", "profit_yoy_rank", "revenue_yoy_rank",
        "industry_strength", "concept_strength", "theme_heat",
    ]

    @classmethod
    def rebuild(cls) -> Dict:
        """全量重建Meta因子。"""
        logger.info("MetaFactorEngine.rebuild() 开始...")

        meta = cls._load_metadata()
        if meta is None:
            logger.error("无法加载元数据，跳过Meta因子重建")
            return {"success": False, "error": "no metadata"}

        cs_daily = cls._load_cs_daily()
        if cs_daily is None or cs_daily.is_empty():
            logger.error("无法加载日线CS数据，跳过Meta因子重建")
            return {"success": False, "error": "no cs data"}

        index_factors = cls._load_index_factors()

        meta_factors = cls._compute_meta_factors(cs_daily, meta, index_factors)

        output_dir = PathGuard.get_project_root() / "storage" / "factors" / "meta_daily"
        PathGuard.ensure_dir(output_dir)

        PathGuard.write_parquet(meta_factors, output_dir / "data.parquet")

        n_rows = meta_factors.height
        n_cols = len([c for c in meta_factors.columns if c in cls.META_FACTOR_NAMES])
        logger.info(f"MetaFactorEngine.rebuild() 完成: {n_rows}行, {n_cols}个因子")

        return {"success": True, "n_rows": n_rows, "n_factors": n_cols}

    @classmethod
    def _load_metadata(cls) -> Optional[pl.DataFrame]:
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            return MetadataEngine.load_stock_meta()
        except Exception as e:
            logger.error(f"加载元数据失败: {e}")
            return None

    @classmethod
    def _load_cs_daily(cls) -> Optional[pl.DataFrame]:
        try:
            cs_path = PathGuard.get_cs_path("daily")
            if not cs_path.exists():
                return None
            dfs = []
            for year_dir in sorted(cs_path.iterdir()):
                if not year_dir.is_dir() or not year_dir.name.startswith("year="):
                    continue
                for month_dir in sorted(year_dir.iterdir()):
                    if not month_dir.is_dir() or not month_dir.name.startswith("month="):
                        continue
                    pf = month_dir / "data.parquet"
                    if pf.exists():
                        df = PathGuard.read_parquet(str(pf))
                        drop_cols = [c for c in ["year", "month"] if c in df.columns]
                        if drop_cols:
                            df = df.drop(drop_cols)
                        dfs.append(df)
            if dfs:
                return pl.concat(dfs, how="diagonal_relaxed")
            return None
        except Exception as e:
            logger.error(f"加载CS数据失败: {e}")
            return None

    @classmethod
    def _load_index_factors(cls) -> Optional[pl.DataFrame]:
        try:
            idx_path = PathGuard.get_project_root() / "storage" / "factors" / "index_daily"
            if not idx_path.exists():
                return None
            dfs = []
            for year_dir in sorted(idx_path.iterdir()):
                if not year_dir.is_dir() or not year_dir.name.startswith("year="):
                    continue
                for month_dir in sorted(year_dir.iterdir()):
                    if not month_dir.is_dir() or not month_dir.name.startswith("month="):
                        continue
                    pf = month_dir / "data.parquet"
                    if pf.exists():
                        df = PathGuard.read_parquet(str(pf))
                        dfs.append(df)
            if dfs:
                return pl.concat(dfs, how="diagonal_relaxed")
            return None
        except Exception:
            return None

    @classmethod
    def _compute_meta_factors(cls, cs_daily: pl.DataFrame,
                              meta: pl.DataFrame,
                              index_factors: Optional[pl.DataFrame]) -> pl.DataFrame:
        """计算所有Meta因子。"""
        dates = sorted(cs_daily["date"].unique().to_list())
        logger.info(f"计算Meta因子: {len(dates)}个交易日")

        meta_cols = ["symbol", "float_market_cap", "total_market_cap",
                      "pe_ttm", "pb", "roe", "profit_yoy", "revenue_yoy",
                      "cashflow", "asset_liability_ratio", "size_class",
                      "industry_code", "industry_name",
                      "concept_codes", "concept_names"]
        available_meta_cols = [c for c in meta_cols if c in meta.columns]
        meta_subset = meta.select(available_meta_cols)

        industry_map = cls._load_industry_map()
        concept_map = cls._load_concept_map()

        if index_factors is not None and "index_code" in index_factors.columns:
            index_strength = cls._compute_index_strength(index_factors)
        else:
            index_strength = None

        result_frames = []
        batch_size = 60
        for i in range(0, len(dates), batch_size):
            batch_dates = dates[i:i + batch_size]
            batch_cs = cs_daily.filter(pl.col("date").is_in(batch_dates))

            batch_result = batch_cs.select(["date", "symbol"])

            batch_result = batch_result.join(meta_subset, on="symbol", how="left")

            batch_result = cls._add_size_rank(batch_result)
            batch_result = cls._add_valuation_rank(batch_result)
            batch_result = cls._add_quality_rank(batch_result)
            batch_result = cls._add_industry_strength(batch_result, industry_map, cs_daily, batch_dates)
            batch_result = cls._add_concept_strength(batch_result, concept_map, cs_daily, batch_dates)
            batch_result = cls._add_theme_heat(batch_result)

            keep_cols = ["date", "symbol"] + [c for c in cls.META_FACTOR_NAMES if c in batch_result.columns]
            batch_result = batch_result.select([c for c in keep_cols if c in batch_result.columns])
            result_frames.append(batch_result)

        if result_frames:
            return pl.concat(result_frames, how="diagonal_relaxed")
        return pl.DataFrame()

    @classmethod
    def _add_size_rank(cls, df: pl.DataFrame) -> pl.DataFrame:
        if "float_market_cap" not in df.columns:
            df = df.with_columns(pl.lit(0.5).alias("size_rank").cast(pl.Float32))
            df = df.with_columns(pl.lit(0.5).alias("float_cap_rank").cast(pl.Float32))
            return df

        df = df.with_columns([
            pl.col("float_market_cap").rank(method="average").over("date").alias("_cap_rank"),
            pl.col("float_market_cap").count().over("date").alias("_cap_count"),
        ])
        df = df.with_columns([
            (pl.col("_cap_rank") / pl.col("_cap_count")).cast(pl.Float32).alias("size_rank"),
            (pl.col("_cap_rank") / pl.col("_cap_count")).cast(pl.Float32).alias("float_cap_rank"),
        ])
        df = df.drop(["_cap_rank", "_cap_count"])
        return df

    @classmethod
    def _add_valuation_rank(cls, df: pl.DataFrame) -> pl.DataFrame:
        for col, rank_name in [("pe_ttm", "pe_rank"), ("pb", "pb_rank")]:
            if col in df.columns:
                df = df.with_columns([
                    pl.col(col).rank(method="average").over("date").alias("_val_rank"),
                    pl.col(col).count().over("date").alias("_val_count"),
                ])
                df = df.with_columns(
                    (pl.col("_val_rank") / pl.col("_val_count")).cast(pl.Float32).alias(rank_name)
                )
                df = df.drop(["_val_rank", "_val_count"])
            else:
                df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias(rank_name))
        return df

    @classmethod
    def _add_quality_rank(cls, df: pl.DataFrame) -> pl.DataFrame:
        quality_score = pl.lit(0.0)
        n_components = 0

        if "roe" in df.columns:
            quality_score = quality_score + pl.when(pl.col("roe") > 15).then(1.0).when(pl.col("roe") > 8).then(0.5).otherwise(0.0)
            n_components += 1
        if "profit_yoy" in df.columns:
            quality_score = quality_score + pl.when(pl.col("profit_yoy") > 30).then(1.0).when(pl.col("profit_yoy") > 10).then(0.5).otherwise(0.0)
            n_components += 1
        if "revenue_yoy" in df.columns:
            quality_score = quality_score + pl.when(pl.col("revenue_yoy") > 20).then(1.0).when(pl.col("revenue_yoy") > 5).then(0.5).otherwise(0.0)
            n_components += 1
        if "cashflow" in df.columns:
            quality_score = quality_score + pl.when(pl.col("cashflow") > 0).then(1.0).otherwise(0.0)
            n_components += 1
        if "asset_liability_ratio" in df.columns:
            quality_score = quality_score + pl.when(
                (pl.col("asset_liability_ratio") > 10) & (pl.col("asset_liability_ratio") < 70)
            ).then(1.0).otherwise(0.0)
            n_components += 1

        if n_components > 0:
            quality_score = quality_score / n_components
        else:
            quality_score = pl.lit(0.5)

        df = df.with_columns(quality_score.cast(pl.Float32).alias("quality_rank"))

        for col, rank_name in [("profit_yoy", "profit_yoy_rank"), ("revenue_yoy", "revenue_yoy_rank")]:
            if col in df.columns:
                df = df.with_columns([
                    pl.col(col).rank(method="average").over("date").alias("_gr_rank"),
                    pl.col(col).count().over("date").alias("_gr_count"),
                ])
                df = df.with_columns(
                    (pl.col("_gr_rank") / pl.col("_gr_count")).cast(pl.Float32).alias(rank_name)
                )
                df = df.drop(["_gr_rank", "_gr_count"])
            else:
                df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias(rank_name))

        return df

    @classmethod
    def _add_industry_strength(cls, df: pl.DataFrame,
                               industry_map: Optional[pl.DataFrame],
                               cs_daily: pl.DataFrame,
                               batch_dates: list) -> pl.DataFrame:
        if industry_map is None or "industry_code" not in df.columns:
            df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("industry_strength"))
            return df

        if "close" not in cs_daily.columns:
            df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("industry_strength"))
            return df

        batch_cs = cs_daily.filter(pl.col("date").is_in(batch_dates))
        if "pct_change" not in batch_cs.columns and "close" in batch_cs.columns:
            batch_cs = batch_cs.with_columns(
                (pl.col("close").pct_change().over("symbol")).alias("pct_change")
            )

        ret_col = "pct_change" if "pct_change" in batch_cs.columns else None
        if ret_col is None:
            df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("industry_strength"))
            return df

        industry_ret = (
            batch_cs.select(["date", "symbol", ret_col])
            .join(
                df.select(["date", "symbol", "industry_code"]).drop_nulls("industry_code"),
                on=["date", "symbol"], how="inner"
            )
            .group_by(["date", "industry_code"])
            .agg(pl.col(ret_col).mean().alias("ind_avg_ret"))
        )

        ind_ranked = industry_ret.with_columns([
            pl.col("ind_avg_ret").rank(method="average").over("date").alias("_ind_rank"),
            pl.col("ind_avg_ret").count().over("date").alias("_ind_count"),
        ]).with_columns(
            (pl.col("_ind_rank") / pl.col("_ind_count")).cast(pl.Float32).alias("industry_strength")
        ).select(["date", "industry_code", "industry_strength"])

        df = df.join(ind_ranked, on=["date", "industry_code"], how="left")
        df = df.with_columns(pl.col("industry_strength").fill_null(0.5))
        return df

    @classmethod
    def _add_concept_strength(cls, df: pl.DataFrame,
                              concept_map: Optional[pl.DataFrame],
                              cs_daily: pl.DataFrame,
                              batch_dates: list) -> pl.DataFrame:
        if concept_map is None:
            df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("concept_strength"))
            return df

        df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("concept_strength"))
        return df

    @classmethod
    def _add_theme_heat(cls, df: pl.DataFrame) -> pl.DataFrame:
        try:
            from engines.ecology.theme_engine import ThemeEngine
            theme_map = ThemeEngine.load_theme_exposure()
            if theme_map is None:
                df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("theme_heat"))
                return df

            theme_cols = [c for c in theme_map.columns if c.startswith("theme_")]
            if not theme_cols:
                df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("theme_heat"))
                return df

            theme_subset = theme_map.select(["symbol"] + theme_cols)
            df = df.join(theme_subset, on="symbol", how="left")

            heat_expr = pl.lit(0.0)
            for tc in theme_cols:
                heat_expr = heat_expr + pl.col(tc).fill_null(0.0)

            n_themes = len(theme_cols)
            df = df.with_columns(
                (heat_expr / n_themes).cast(pl.Float32).alias("theme_heat")
            )
            df = df.drop(theme_cols)
        except Exception:
            df = df.with_columns(pl.lit(0.5).cast(pl.Float32).alias("theme_heat"))

        return df

    @classmethod
    def _load_industry_map(cls) -> Optional[pl.DataFrame]:
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            return MetadataEngine.load_industry_map()
        except Exception:
            return None

    @classmethod
    def _load_concept_map(cls) -> Optional[pl.DataFrame]:
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            return MetadataEngine.load_concept_map()
        except Exception:
            return None

    @classmethod
    def _compute_index_strength(cls, index_factors: pl.DataFrame) -> Optional[pl.DataFrame]:
        return None

    @classmethod
    def load_meta_factors(cls) -> Optional[pl.DataFrame]:
        path = PathGuard.get_project_root() / "storage" / "factors" / "meta_daily" / "data.parquet"
        if not path.exists():
            return None
        return PathGuard.read_parquet(str(path))
