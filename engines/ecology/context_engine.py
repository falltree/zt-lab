"""Context Engine — Alpha文明OS Civilization Data Layer。

将市场级指数/行业/概念数据映射为每只股票的上下文特征。

三层上下文:
1. Index Context: 宽基指数市场特征广播到每只股票
2. Industry Context: 行业指数特征映射到所属行业股票
3. Concept Context: 概念指数特征映射到所属概念股票

输出:
- storage/context/index/daily/year={y}/month={m:02d}/data.parquet
- storage/context/industry/daily/year={y}/month={m:02d}/data.parquet
- storage/context/concept/daily/year={y}/month={m:02d}/data.parquet
"""
import gc
import polars as pl
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("context_engine", "datahub")

INDEX_CODES = {
    "999999": "上证指数",
    "000300": "沪深300",
    "000905": "中证500",
    "000852": "中证1000",
    "399006": "创业板指",
}


class ContextEngine:
    """Alpha文明OS - Civilization Data Layer
    将市场级指数/行业/概念数据映射为每只股票的上下文特征
    """

    @classmethod
    def _get_context_base_path(cls, context_type: str) -> Path:
        return PathGuard.get_project_root() / "storage" / "context" / context_type / "daily"

    @classmethod
    def _get_year_month_partitions(cls, base_path: Path) -> List[Tuple[int, int]]:
        partitions = []
        if not base_path.exists():
            return partitions
        for year_dir in sorted(base_path.iterdir()):
            if not year_dir.is_dir() or not year_dir.name.startswith("year="):
                continue
            y = int(year_dir.name.split("=")[1])
            for month_dir in sorted(year_dir.iterdir()):
                if not month_dir.is_dir() or not month_dir.name.startswith("month="):
                    continue
                m = int(month_dir.name.split("=")[1])
                partitions.append((y, m))
        return partitions

    @classmethod
    def _get_cs_partitions(cls) -> List[Tuple[int, int]]:
        cs_path = PathGuard.get_cs_path("daily")
        return cls._get_year_month_partitions(cs_path)

    @classmethod
    def _load_index_data_for_codes(
        cls, codes: List[str]
    ) -> Optional[pl.DataFrame]:
        index_dir = PathGuard.get_project_root() / "storage" / "raw" / "index_daily"
        if not index_dir.exists():
            logger.warning("Index daily directory not found")
            return None

        parquet_files = sorted(index_dir.rglob("data.parquet"))
        if not parquet_files:
            return None

        dfs = []
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(str(pf))
                df = df.filter(pl.col("index_code").is_in(codes))
                if df.height > 0:
                    dfs.append(df)
            except Exception:
                continue

        if not dfs:
            return None

        return pl.concat(dfs, how="diagonal_relaxed").sort(["index_code", "date"])

    @classmethod
    def _load_cs_symbol_dates(cls, year: int, month: int) -> Optional[pl.DataFrame]:
        cs_path = PathGuard.get_cs_path("daily", year, month) / "data.parquet"
        if not cs_path.exists():
            return None
        try:
            return PathGuard.read_parquet(
                str(cs_path), columns=["symbol", "date"]
            )
        except Exception:
            return None

    @classmethod
    def _load_market_style(cls) -> Optional[pl.DataFrame]:
        f = PathGuard.get_project_root() / "storage" / "market" / "market_style.parquet"
        if not f.exists():
            return None
        try:
            return PathGuard.read_parquet(str(f))
        except Exception:
            return None

    @classmethod
    def _load_industry_rotation(cls) -> Optional[pl.DataFrame]:
        f = (
            PathGuard.get_project_root()
            / "storage"
            / "market"
            / "industry_rotation.parquet"
        )
        if not f.exists():
            return None
        try:
            return PathGuard.read_parquet(str(f))
        except Exception:
            return None

    @classmethod
    def _load_concept_rotation(cls) -> Optional[pl.DataFrame]:
        f = (
            PathGuard.get_project_root()
            / "storage"
            / "market"
            / "concept_rotation.parquet"
        )
        if not f.exists():
            return None
        try:
            return PathGuard.read_parquet(str(f))
        except Exception:
            return None

    @classmethod
    def _load_industry_map(cls) -> Optional[pl.DataFrame]:
        f = PathGuard.get_meta_path("industry_map.parquet")
        if not f.exists():
            return None
        try:
            return PathGuard.read_parquet(str(f))
        except Exception:
            return None

    @classmethod
    def _load_concept_map(cls) -> Optional[pl.DataFrame]:
        f = PathGuard.get_meta_path("concept_map.parquet")
        if not f.exists():
            return None
        try:
            return PathGuard.read_parquet(str(f))
        except Exception:
            return None

    @classmethod
    def build_index_context(cls) -> Dict:
        """生成指数上下文特征。

        加载宽基指数数据，计算市场级特征，广播到每只股票。
        输出: storage/context/index/daily/year={y}/month={m:02d}/data.parquet
        """
        logger.info("ContextEngine: build_index_context started")

        index_data = cls._load_index_data_for_codes(list(INDEX_CODES.keys()))
        if index_data is None or index_data.is_empty():
            logger.warning("No index data found for broad market indices")
            return {"status": "error", "message": "no index data"}

        index_data = index_data.sort(["index_code", "date"])

        index_data = index_data.with_columns([
            pl.col("close").pct_change(1).over("index_code").alias("return_1d"),
            pl.col("close").pct_change(5).over("index_code").alias("return_5d"),
            pl.col("close").rolling_mean(5).over("index_code").alias("ma5"),
            pl.col("close").rolling_mean(20).over("index_code").alias("ma20"),
            pl.col("close").pct_change(1).rolling_std(20).over("index_code").alias(
                "volatility_20d"
            ),
        ])

        index_data = index_data.with_columns([
            (pl.col("close") / pl.col("ma5") - 1).alias("ma5_gap"),
            (pl.col("close") / pl.col("ma20") - 1).alias("ma20_gap"),
            pl.when(pl.col("ma5") > pl.col("ma20"))
            .then(pl.lit(1.0))
            .otherwise(pl.lit(-1.0))
            .alias("trend"),
        ])

        market_style = cls._load_market_style()
        breadth_col = None
        if market_style is not None and not market_style.is_empty():
            breadth_col = market_style.select(["date", "industry_breadth"])

        primary_index = index_data.filter(
            pl.col("index_code") == "999999"
        ).select([
            "date",
            pl.col("return_1d").alias("index_return_1d"),
            pl.col("return_5d").alias("index_return_5d"),
            pl.col("ma5_gap").alias("index_ma5_gap"),
            pl.col("ma20_gap").alias("index_ma20_gap"),
            pl.col("trend").alias("index_trend"),
            pl.col("volatility_20d").alias("index_volatility"),
        ])

        if primary_index.is_empty():
            logger.warning("No 999999 index data, trying 000300")
            primary_index = index_data.filter(
                pl.col("index_code") == "000300"
            ).select([
                "date",
                pl.col("return_1d").alias("index_return_1d"),
                pl.col("return_5d").alias("index_return_5d"),
                pl.col("ma5_gap").alias("index_ma5_gap"),
                pl.col("ma20_gap").alias("index_ma20_gap"),
                pl.col("trend").alias("index_trend"),
                pl.col("volatility_20d").alias("index_volatility"),
            ])

        if primary_index.is_empty():
            logger.warning("No primary index data available")
            return {"status": "error", "message": "no primary index data"}

        if breadth_col is not None and not breadth_col.is_empty():
            primary_index = primary_index.join(breadth_col, on="date", how="left")
            if "industry_breadth" in primary_index.columns:
                primary_index = primary_index.rename({"industry_breadth": "index_breadth"})
        else:
            primary_index = primary_index.with_columns(
                pl.lit(None).cast(pl.Float64).alias("index_breadth")
            )

        output_base = cls._get_context_base_path("index")
        partitions = cls._get_cs_partitions()
        total_rows = 0

        for y, m in partitions:
            cs_df = cls._load_cs_symbol_dates(y, m)
            if cs_df is None or cs_df.is_empty():
                continue

            month_dates = cs_df.select("date").unique()
            month_index = primary_index.join(month_dates, on="date", how="inner")

            if month_index.is_empty():
                continue

            result = cs_df.join(month_index, on="date", how="inner")

            result = result.select([
                "symbol",
                "date",
                "index_return_1d",
                "index_return_5d",
                "index_ma5_gap",
                "index_ma20_gap",
                "index_trend",
                "index_volatility",
                "index_breadth",
            ]).sort(["symbol", "date"])

            part_dir = output_base / f"year={y}" / f"month={m:02d}"
            PathGuard.ensure_dir(part_dir)
            PathGuard.write_parquet(result, part_dir / "data.parquet")

            total_rows += result.height
            gc.collect()

        logger.info(
            f"ContextEngine: build_index_context complete - {total_rows} rows, "
            f"{len(partitions)} partitions"
        )

        return {"status": "ok", "total_rows": total_rows, "partitions": len(partitions)}

    @classmethod
    def build_industry_context(cls) -> Dict:
        """生成行业上下文特征。

        加载行业指数数据和行业映射，计算行业特征映射到每只股票。
        输出: storage/context/industry/daily/year={y}/month={m:02d}/data.parquet
        """
        logger.info("ContextEngine: build_industry_context started")

        industry_map = cls._load_industry_map()
        if industry_map is None or industry_map.is_empty():
            logger.warning("No industry_map data found")
            return {"status": "error", "message": "no industry_map"}

        industry_codes = industry_map.select("sector_code").unique()["sector_code"].to_list()

        index_data = cls._load_index_data_for_codes(industry_codes)
        if index_data is None or index_data.is_empty():
            logger.warning("No industry index data found")
            return {"status": "error", "message": "no industry index data"}

        index_data = index_data.sort(["index_code", "date"])

        index_data = index_data.with_columns([
            pl.col("close").pct_change(1).over("index_code").alias("return_1d"),
            pl.col("close").pct_change(5).over("index_code").alias("return_5d"),
            pl.col("close").pct_change(20).over("index_code").alias("return_20d"),
            pl.col("volume").rolling_mean(5).over("index_code").alias("vol_ma5"),
        ])

        index_data = index_data.with_columns([
            (pl.col("volume") / pl.col("vol_ma5")).alias("volume_ratio"),
        ])

        industry_rotation = cls._load_industry_rotation()
        rotation_col = None
        if industry_rotation is not None and not industry_rotation.is_empty():
            rotation_col = industry_rotation.select(["date", "sector_breadth"])

        output_base = cls._get_context_base_path("industry")
        partitions = cls._get_cs_partitions()
        total_rows = 0

        for y, m in partitions:
            cs_df = cls._load_cs_symbol_dates(y, m)
            if cs_df is None or cs_df.is_empty():
                continue

            month_dates = cs_df.select("date").unique()
            month_index = index_data.join(month_dates, on="date", how="inner")

            if month_index.is_empty():
                continue

            month_index = month_index.with_columns([
                pl.col("return_20d")
                .rank(descending=True)
                .over("date")
                .alias("strength_rank"),
                pl.col("return_1d")
                .rank(descending=True)
                .over("date")
                .alias("day_rank"),
                pl.col("return_20d")
                .rank(method="ordinal")
                .over("date")
                .alias("total_count_tmp"),
            ])

            n_industries = month_index.select(
                pl.col("index_code").n_unique()
            ).item()

            month_index = month_index.with_columns([
                (1.0 - (pl.col("strength_rank") - 1) / pl.lit(max(n_industries - 1, 1))).alias(
                    "industry_strength"
                ),
                pl.col("day_rank").alias("industry_rank"),
            ])

            month_index = month_index.with_columns([
                (
                    pl.col("return_20d") * 0.5
                    + pl.col("volume_ratio") * 0.3
                    + pl.col("return_5d") * 0.2
                ).alias("industry_momentum"),
            ])

            month_index_features = month_index.select([
                "date",
                pl.col("index_code").alias("sector_code"),
                "industry_strength",
                "industry_rank",
                pl.col("return_5d").alias("industry_return_5d"),
                pl.col("return_20d").alias("industry_return_20d"),
                "industry_momentum",
                pl.col("volume_ratio").alias("industry_volume_ratio"),
            ])

            month_map = industry_map.filter(
                pl.col("sector_code").is_in(
                    month_index_features["sector_code"].unique().to_list()
                )
            ).select(["symbol", "sector_code"])

            result = cs_df.join(month_map, on="symbol", how="inner")
            result = result.join(month_index_features, on=["date", "sector_code"], how="inner")

            if rotation_col is not None and not rotation_col.is_empty():
                result = result.join(rotation_col, on="date", how="left")
                result = result.rename({"sector_breadth": "industry_breadth"})
            else:
                result = result.with_columns(
                    pl.lit(None).cast(pl.Float64).alias("industry_breadth")
                )

            result = result.select([
                "symbol",
                "date",
                "sector_code",
                "industry_strength",
                "industry_rank",
                "industry_return_5d",
                "industry_return_20d",
                "industry_momentum",
                "industry_breadth",
                "industry_volume_ratio",
            ]).sort(["symbol", "date"])

            part_dir = output_base / f"year={y}" / f"month={m:02d}"
            PathGuard.ensure_dir(part_dir)
            PathGuard.write_parquet(result, part_dir / "data.parquet")

            total_rows += result.height
            gc.collect()

        logger.info(
            f"ContextEngine: build_industry_context complete - {total_rows} rows, "
            f"{len(partitions)} partitions"
        )

        return {"status": "ok", "total_rows": total_rows, "partitions": len(partitions)}

    @classmethod
    def build_concept_context(cls) -> Dict:
        """生成概念上下文特征。

        加载概念指数数据和概念映射，计算概念特征映射到每只股票。
        一只股票可能属于多个概念，取平均值。
        输出: storage/context/concept/daily/year={y}/month={m:02d}/data.parquet
        """
        logger.info("ContextEngine: build_concept_context started")

        concept_map = cls._load_concept_map()
        if concept_map is None or concept_map.is_empty():
            logger.warning("No concept_map data found")
            return {"status": "error", "message": "no concept_map"}

        concept_codes = concept_map.select("sector_code").unique()["sector_code"].to_list()

        index_data = cls._load_index_data_for_codes(concept_codes)
        if index_data is None or index_data.is_empty():
            logger.warning("No concept index data found")
            return {"status": "error", "message": "no concept index data"}

        index_data = index_data.sort(["index_code", "date"])

        index_data = index_data.with_columns([
            pl.col("close").pct_change(5).over("index_code").alias("return_5d"),
            pl.col("close").pct_change(20).over("index_code").alias("return_20d"),
            pl.col("volume").rolling_mean(5).over("index_code").alias("vol_ma5"),
        ])

        index_data = index_data.with_columns([
            (pl.col("volume") / pl.col("vol_ma5")).alias("volume_ratio"),
        ])

        concept_rotation = cls._load_concept_rotation()
        rotation_col = None
        if concept_rotation is not None and not concept_rotation.is_empty():
            rotation_col = concept_rotation.select(["date", "rotation_speed"])

        output_base = cls._get_context_base_path("concept")
        partitions = cls._get_cs_partitions()
        total_rows = 0

        for y, m in partitions:
            cs_df = cls._load_cs_symbol_dates(y, m)
            if cs_df is None or cs_df.is_empty():
                continue

            month_dates = cs_df.select("date").unique()
            month_index = index_data.join(month_dates, on="date", how="inner")

            if month_index.is_empty():
                continue

            month_index = month_index.with_columns([
                pl.col("return_20d")
                .rank(descending=True)
                .over("date")
                .alias("strength_rank"),
                pl.col("return_20d")
                .rank(descending=True)
                .over("date")
                .alias("heat_rank"),
            ])

            n_concepts = month_index.select(
                pl.col("index_code").n_unique()
            ).item()

            month_index = month_index.with_columns([
                (1.0 - (pl.col("strength_rank") - 1) / pl.lit(max(n_concepts - 1, 1))).alias(
                    "theme_strength"
                ),
                (1.0 - (pl.col("heat_rank") - 1) / pl.lit(max(n_concepts - 1, 1))).alias(
                    "theme_heat"
                ),
                pl.col("return_5d")
                .diff(5)
                .over("index_code")
                .alias("momentum_change_5d"),
            ])

            concept_features = month_index.select([
                "date",
                pl.col("index_code").alias("sector_code"),
                "theme_heat",
                "heat_rank",
                "theme_strength",
                pl.col("momentum_change_5d").alias("theme_acceleration"),
                pl.col("volume_ratio").alias("theme_volume_expansion"),
            ])

            month_map = concept_map.filter(
                pl.col("sector_code").is_in(
                    concept_features["sector_code"].unique().to_list()
                )
            ).select(["symbol", "sector_code"])

            stock_concept = cs_df.join(month_map, on="symbol", how="inner")
            stock_concept = stock_concept.join(
                concept_features, on=["date", "sector_code"], how="inner"
            )

            result = stock_concept.group_by(["symbol", "date"]).agg([
                pl.col("theme_heat").mean().alias("theme_heat"),
                pl.col("heat_rank").min().alias("theme_rank"),
                pl.col("theme_strength").mean().alias("theme_strength"),
                pl.col("theme_acceleration").mean().alias("theme_acceleration"),
                pl.col("theme_volume_expansion").mean().alias("theme_volume_expansion"),
            ])

            if rotation_col is not None and not rotation_col.is_empty():
                result = result.join(rotation_col, on="date", how="left")
                result = result.rename({"rotation_speed": "theme_rotation_speed"})
            else:
                result = result.with_columns(
                    pl.lit(None).cast(pl.Float64).alias("theme_rotation_speed")
                )

            result = result.select([
                "symbol",
                "date",
                "theme_heat",
                "theme_rank",
                "theme_strength",
                "theme_rotation_speed",
                "theme_acceleration",
                "theme_volume_expansion",
            ]).sort(["symbol", "date"])

            part_dir = output_base / f"year={y}" / f"month={m:02d}"
            PathGuard.ensure_dir(part_dir)
            PathGuard.write_parquet(result, part_dir / "data.parquet")

            total_rows += result.height
            gc.collect()

        logger.info(
            f"ContextEngine: build_concept_context complete - {total_rows} rows, "
            f"{len(partitions)} partitions"
        )

        return {"status": "ok", "total_rows": total_rows, "partitions": len(partitions)}

    @classmethod
    def build_all(cls) -> Dict:
        """按顺序构建所有上下文特征。"""
        logger.info("ContextEngine: build_all started")

        results = {}

        index_result = cls.build_index_context()
        results["index"] = index_result

        industry_result = cls.build_industry_context()
        results["industry"] = industry_result

        concept_result = cls.build_concept_context()
        results["concept"] = concept_result

        logger.info(f"ContextEngine: build_all complete - {results}")

        return results

    @classmethod
    def load_context(
        cls, freq: str = "daily", context_type: Optional[str] = None
    ) -> Optional[pl.LazyFrame]:
        """加载上下文数据。

        Args:
            freq: 频率，默认daily
            context_type: 上下文类型 (index/industry/concept)，None则加载所有并join

        Returns:
            Polars LazyFrame
        """
        if context_type is not None:
            base_path = (
                PathGuard.get_project_root()
                / "storage"
                / "context"
                / context_type
                / freq
            )
            if not base_path.exists():
                logger.warning(f"Context path not found: {base_path}")
                return None
            return PathGuard.scan_parquet(str(base_path))

        types = ["index", "industry", "concept"]
        lazy_frames = []

        for ct in types:
            base_path = (
                PathGuard.get_project_root()
                / "storage"
                / "context"
                / ct
                / freq
            )
            if not base_path.exists():
                logger.warning(f"Context path not found for type={ct}: {base_path}")
                continue

            lf = PathGuard.scan_parquet(str(base_path))
            lazy_frames.append((ct, lf))

        if not lazy_frames:
            logger.warning("No context data found for any type")
            return None

        if len(lazy_frames) == 1:
            return lazy_frames[0][1]

        result_lf = lazy_frames[0][1]
        for ct, lf in lazy_frames[1:]:
            result_lf = result_lf.join(lf, on=["symbol", "date"], how="outer_coalesce")

        return result_lf
