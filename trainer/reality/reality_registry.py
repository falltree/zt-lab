"""Reality Registry - ACOS 2.1-7 实盘注册表。

管理 Reality Score 的注册、加载、保存、查询等。
支持 Historical/Live RS 分离与 EMA 趋势追踪。

存储: storage/reality/reality_scores.parquet
"""
import polars as pl
from typing import Optional
from datetime import datetime

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("reality_registry", "trainhub")

# ---------------------------------------------------------------------------
# Score Schema
# ---------------------------------------------------------------------------
SCORE_SCHEMA = {
    "date": pl.Utf8,
    "species_id": pl.Utf8,
    "prediction_accuracy": pl.Float64,
    "ic_score": pl.Float64,
    "return_score": pl.Float64,
    "turnover_penalty": pl.Float64,
    "drawdown_penalty": pl.Float64,
    "reality_score": pl.Float64,
    "historical_fitness": pl.Float64,
    "survival_score": pl.Float64,
    "historical_rs": pl.Float64,
    "live_rs": pl.Float64,
    "historical_weight": pl.Float64,
    "live_weight": pl.Float64,
}


class RealityRegistry:
    """ACOS 2.1-7 实盘注册表。

    管理 Reality Score 的注册、加载、保存、查询等。
    支持 Historical/Live RS 分离与 EMA 趋势追踪。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def register(cls, score_df: pl.DataFrame) -> pl.DataFrame:
        """注册 Reality Score 到注册表。

        如果同一天同一物种已有记录则更新，否则追加。

        Args:
            score_df: Reality Score DataFrame，必须包含 date, species_id 列。

        Returns:
            更新后的完整注册表。
        """
        existing = cls.load()

        # Migrate score_df to current schema
        score_df = cls._migrate_schema(score_df)

        if existing.is_empty():
            cls.save(score_df)
            logger.info(f"Registered {score_df.height} reality scores (new registry)")
            return score_df

        # Remove existing records with same date+species_id
        if "date" in score_df.columns and "species_id" in score_df.columns:
            new_keys = set(
                zip(score_df["date"].to_list(), score_df["species_id"].to_list())
            )

            existing = existing.filter(
                ~(
                    pl.col("date").is_in([k[0] for k in new_keys])
                    & pl.col("species_id").is_in([k[1] for k in new_keys])
                )
            )

        combined = pl.concat([existing, score_df])
        cls.save(combined)

        logger.info(f"Registered reality scores: total={combined.height}")
        return combined

    @classmethod
    def load(cls) -> pl.DataFrame:
        """加载 Reality Score 注册表。

        Returns:
            Reality Score DataFrame，文件不存在时返回空 DataFrame。
        """
        path = PathGuard.get_reality_path("scores", "reality_scores.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=SCORE_SCHEMA)
        df = PathGuard.read_parquet(path)
        df = cls._migrate_schema(df)
        return df

    @classmethod
    def save(cls, registry_df: pl.DataFrame) -> None:
        """保存 Reality Score 注册表。

        Args:
            registry_df: Reality Score DataFrame。
        """
        path = PathGuard.get_reality_path("scores", "reality_scores.parquet")
        PathGuard.write_parquet(registry_df, path)
        logger.info(f"Reality scores saved: {registry_df.height} records -> {path}")

    @classmethod
    def get_latest(cls, species_id: Optional[str] = None) -> pl.DataFrame:
        """获取最新的 Reality Score 记录。

        Args:
            species_id: 物种 ID。不传则返回所有物种的最新记录。

        Returns:
            最新 Reality Score DataFrame。
        """
        registry = cls.load()
        if registry.is_empty():
            return registry

        if species_id and "species_id" in registry.columns:
            registry = registry.filter(pl.col("species_id") == species_id)

        if "date" in registry.columns:
            latest = (
                registry.sort("date", descending=True)
                .group_by("species_id")
                .first()
            )
            return latest

        return registry

    @classmethod
    def get_latest_score(cls, species_id: str) -> Optional[float]:
        """获取物种的最新 RS 值 (用于 EMA 更新)。

        Args:
            species_id: 物种 ID。

        Returns:
            最新的 reality_score 值，无记录时返回 None。
        """
        latest = cls.get_latest(species_id)
        if latest.is_empty():
            return None

        if "reality_score" in latest.columns:
            val = latest["reality_score"][0]
            if val is not None:
                return float(val)

        return None

    @classmethod
    def get_species_trend(cls, species_id: str, n: int = 10) -> dict:
        """获取物种 RS 趋势 (最近 N 条记录)。

        Args:
            species_id: 物种 ID。
            n: 返回的记录数。

        Returns:
            包含趋势信息的字典: trend (上升/下降/平稳), values, dates。
        """
        registry = cls.load()
        if registry.is_empty():
            return {
                "trend": "unknown",
                "values": [],
                "dates": [],
                "delta": 0.0,
            }

        species_records = registry.filter(pl.col("species_id") == species_id)

        if species_records.is_empty():
            return {
                "trend": "unknown",
                "values": [],
                "dates": [],
                "delta": 0.0,
            }

        if "date" in species_records.columns:
            species_records = species_records.sort("date", descending=True).head(n)
            species_records = species_records.sort("date")

        if species_records.is_empty() or "reality_score" not in species_records.columns:
            return {
                "trend": "unknown",
                "values": [],
                "dates": [],
                "delta": 0.0,
            }

        values = species_records["reality_score"].to_list()
        dates = species_records["date"].to_list() if "date" in species_records.columns else []

        # Determine trend
        if len(values) < 2:
            trend = "unknown"
            delta = 0.0
        else:
            delta = values[-1] - values[0]
            if delta > 0.05:
                trend = "rising"
            elif delta < -0.05:
                trend = "declining"
            else:
                trend = "stable"

        return {
            "trend": trend,
            "values": values,
            "dates": dates,
            "delta": delta,
        }

    @classmethod
    def stats(cls) -> dict:
        """返回 Reality Score 统计信息。

        Returns:
            包含记录数、物种数、平均分等统计字典。
        """
        registry = cls.load()
        if registry.is_empty():
            return {
                "total_records": 0,
                "n_species": 0,
                "avg_reality_score": 0.0,
                "avg_survival_score": 0.0,
                "avg_historical_rs": 0.0,
                "avg_live_rs": 0.0,
                "date_range": None,
            }

        n_species = registry["species_id"].n_unique() if "species_id" in registry.columns else 0

        avg_reality = float(registry["reality_score"].mean()) if "reality_score" in registry.columns else 0.0
        avg_survival = float(registry["survival_score"].mean()) if "survival_score" in registry.columns else 0.0
        avg_historical_rs = float(registry["historical_rs"].mean()) if "historical_rs" in registry.columns else 0.0
        avg_live_rs = float(registry["live_rs"].mean()) if "live_rs" in registry.columns else 0.0

        date_range = None
        if "date" in registry.columns:
            date_range = f"{registry['date'].min()} ~ {registry['date'].max()}"

        return {
            "total_records": registry.height,
            "n_species": n_species,
            "avg_reality_score": avg_reality,
            "avg_survival_score": avg_survival,
            "avg_historical_rs": avg_historical_rs,
            "avg_live_rs": avg_live_rs,
            "date_range": date_range,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _migrate_schema(cls, df: pl.DataFrame) -> pl.DataFrame:
        """迁移旧 schema 到当前 schema。

        确保所有必要列存在，缺失列用默认值填充。

        Args:
            df: 可能使用旧 schema 的 DataFrame。

        Returns:
            迁移后的 DataFrame。
        """
        if df.is_empty():
            return df

        existing_cols = set(df.columns)

        defaults = {
            "date": "",
            "species_id": "",
            "prediction_accuracy": 0.0,
            "ic_score": 0.0,
            "return_score": 0.0,
            "turnover_penalty": 0.0,
            "drawdown_penalty": 0.0,
            "reality_score": 0.0,
            "historical_fitness": 0.0,
            "survival_score": 0.0,
            "historical_rs": 0.0,
            "live_rs": 0.0,
            "historical_weight": 0.7,
            "live_weight": 0.3,
        }

        for col, default_val in defaults.items():
            if col not in existing_cols:
                df = df.with_columns(pl.lit(default_val).alias(col))

        # Ensure column order matches schema
        ordered_cols = [c for c in SCORE_SCHEMA.keys() if c in df.columns]
        df = df.select(ordered_cols)

        return df
