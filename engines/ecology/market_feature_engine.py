"""Market Feature Engine — 市场特征引擎。

核心功能:
1. 计算全市场指数的日频特征（收益率/波动率/成交量/动量）
2. 集成IndexClassifier自动分类（category/style/theme_tags）
3. 动量评分 = return_20d*0.4 + return_5d*0.3 + volume_ma5_ratio*0.3
4. 缓存到 storage/market/market_features.parquet

输出列:
date, index_code, index_name, index_type, category, style, theme_tags,
return_1d, return_5d, return_10d, return_20d,
volatility_5d, volatility_20d,
volume_change_1d, volume_change_5d, volume_ma5_ratio,
momentum_score
"""
import polars as pl
from typing import Dict, List, Optional
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("market_feature_engine", "datahub")

OUTPUT_SUBDIR = Path("storage") / "market"
OUTPUT_FILENAME = "market_features.parquet"


class MarketFeatureEngine:

    @classmethod
    def rebuild(cls) -> Dict:
        logger.info("Market Feature Engine: rebuild started")

        from engines.ecology.index_raw_engine import IndexRawEngine
        from engines.ecology.index_classifier import build_full_registry

        raw_data = IndexRawEngine.load_index_data()
        if raw_data is None or raw_data.is_empty():
            logger.warning("No index raw data for market features")
            return {"status": "error", "message": "no raw data"}

        catalog = IndexRawEngine.load_index_catalog()
        registry = build_full_registry(catalog_df=catalog)

        features = cls._compute_features(raw_data, registry)

        output_dir = PathGuard.get_project_root() / OUTPUT_SUBDIR
        PathGuard.ensure_dir(output_dir)
        PathGuard.write_parquet(features, output_dir / OUTPUT_FILENAME)

        n_indices = features["index_code"].n_unique()
        n_rows = features.height
        date_range = (
            str(features["date"].min()),
            str(features["date"].max()),
        )

        logger.info(
            f"Market Feature Engine: rebuild complete - "
            f"{n_indices} indices, {n_rows} rows, "
            f"{date_range[0]} ~ {date_range[1]}"
        )

        return {
            "status": "ok",
            "n_indices": n_indices,
            "n_rows": n_rows,
            "date_range": date_range,
        }

    @classmethod
    def update(cls, last_date: str = None) -> Dict:
        output_dir = PathGuard.get_project_root() / OUTPUT_SUBDIR
        cache_file = output_dir / OUTPUT_FILENAME

        if not cache_file.exists():
            return cls.rebuild()

        existing = PathGuard.read_parquet(str(cache_file))
        if existing.is_empty():
            return cls.rebuild()

        existing_max = str(existing["date"].max())

        from engines.ecology.index_raw_engine import IndexRawEngine

        raw_max_date = None
        raw_dir = PathGuard.get_project_root() / "storage" / "raw" / "index_daily"
        if raw_dir.exists():
            for pf in raw_dir.rglob("data.parquet"):
                try:
                    df = PathGuard.read_parquet(str(pf), columns=["date"])
                    if df.height > 0:
                        d = str(df["date"].max())
                        if raw_max_date is None or d > raw_max_date:
                            raw_max_date = d
                except Exception:
                    continue

        if raw_max_date is None or raw_max_date <= existing_max:
            logger.info("Market Feature Engine: no new data to update")
            return {"status": "ok", "n_new_rows": 0}

        logger.info(
            f"Market Feature Engine: incremental update "
            f"{existing_max} -> {raw_max_date}"
        )
        return cls.rebuild()

    @classmethod
    def load(cls, index_code: str = None,
             start_date: str = None,
             end_date: str = None) -> Optional[pl.DataFrame]:
        output_dir = PathGuard.get_project_root() / OUTPUT_SUBDIR
        cache_file = output_dir / OUTPUT_FILENAME
        if not cache_file.exists():
            return None

        df = PathGuard.read_parquet(str(cache_file))
        if df.is_empty():
            return None

        if index_code:
            df = df.filter(pl.col("index_code") == index_code)

        if start_date:
            df = df.filter(pl.col("date") >= pl.lit(start_date).str.to_date())

        if end_date:
            df = df.filter(pl.col("date") <= pl.lit(end_date).str.to_date())

        return df.sort(["index_code", "date"])

    @classmethod
    def get_latest_features(cls) -> Optional[pl.DataFrame]:
        df = cls.load()
        if df is None or df.is_empty():
            return None

        latest_date = df["date"].max()
        return df.filter(pl.col("date") == latest_date).sort(
            "momentum_score", descending=True
        )

    @classmethod
    def get_top_sectors(cls, n: int = 5) -> Optional[pl.DataFrame]:
        latest = cls.get_latest_features()
        if latest is None or latest.is_empty():
            return None

        sector_latest = latest.filter(
            pl.col("index_type").is_in(["industry", "concept"])
        )

        return sector_latest.head(n)

    @classmethod
    def _compute_features(
        cls,
        raw_data: pl.DataFrame,
        registry: Dict,
    ) -> pl.DataFrame:
        df = raw_data.sort(["index_code", "date"])

        df = df.with_columns([
            pl.col("close").pct_change(1).over("index_code").alias("return_1d"),
            pl.col("close").pct_change(5).over("index_code").alias("return_5d"),
            pl.col("close").pct_change(10).over("index_code").alias("return_10d"),
            pl.col("close").pct_change(20).over("index_code").alias("return_20d"),
        ])

        df = df.with_columns([
            (pl.col("return_1d")
             .rolling_std(window_size=5)
             .over("index_code")
             .alias("volatility_5d")),
            (pl.col("return_1d")
             .rolling_std(window_size=20)
             .over("index_code")
             .alias("volatility_20d")),
        ])

        df = df.with_columns([
            pl.col("volume").pct_change(1).over("index_code").alias("volume_change_1d"),
            pl.col("volume").pct_change(5).over("index_code").alias("volume_change_5d"),
        ])

        df = df.with_columns([
            (pl.col("volume")
             .rolling_mean(window_size=5)
             .over("index_code")
             .alias("volume_ma5")),
        ])

        df = df.with_columns([
            (pl.col("volume") / pl.col("volume_ma5")).alias("volume_ma5_ratio"),
        ])

        df = df.with_columns([
            (pl.col("return_20d") * 0.4
             + pl.col("return_5d") * 0.3
             + pl.col("volume_ma5_ratio") * 0.3
             - 0.3).alias("momentum_score"),
        ])

        df = df.with_columns([
            pl.col("momentum_score").round(6),
            pl.col("return_1d").round(6),
            pl.col("return_5d").round(6),
            pl.col("return_10d").round(6),
            pl.col("return_20d").round(6),
            pl.col("volatility_5d").round(6),
            pl.col("volatility_20d").round(6),
            pl.col("volume_change_1d").round(6),
            pl.col("volume_change_5d").round(6),
            pl.col("volume_ma5_ratio").round(6),
        ])

        df = cls._attach_classifier_columns(df, registry)

        output_cols = [
            "date", "index_code", "index_name", "index_type",
            "category", "style", "theme_tags",
            "return_1d", "return_5d", "return_10d", "return_20d",
            "volatility_5d", "volatility_20d",
            "volume_change_1d", "volume_change_5d", "volume_ma5_ratio",
            "momentum_score",
        ]

        available = [c for c in output_cols if c in df.columns]
        df = df.select(available)

        df = df.drop_nulls(subset=["return_1d"])

        return df.sort(["index_code", "date"])

    @classmethod
    def _attach_classifier_columns(
        cls,
        df: pl.DataFrame,
        registry: Dict,
    ) -> pl.DataFrame:
        rows = []
        for code, meta in registry.items():
            rows.append({
                "index_code": code,
                "index_type": meta.index_type or "",
                "category": meta.category or "",
                "style": meta.style or "",
                "theme_tags": meta.theme_tags or "",
            })

        if not rows:
            df = df.with_columns([
                pl.lit("").alias("index_type"),
                pl.lit("").alias("category"),
                pl.lit("").alias("style"),
                pl.lit("").alias("theme_tags"),
            ])
            return df

        meta_df = pl.DataFrame(rows)

        existing_codes = set(df["index_code"].unique().to_list())
        missing_codes = existing_codes - set(registry.keys())
        if missing_codes:
            missing_rows = [{"index_code": c, "index_type": "", "category": "",
                             "style": "", "theme_tags": ""} for c in missing_codes]
            meta_df = pl.concat([meta_df, pl.DataFrame(missing_rows)], how="diagonal_relaxed")

        df = df.join(meta_df, on="index_code", how="left")

        df = df.with_columns([
            pl.col("index_type").fill_null(""),
            pl.col("category").fill_null(""),
            pl.col("style").fill_null(""),
            pl.col("theme_tags").fill_null(""),
        ])

        return df
