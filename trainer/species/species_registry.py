"""Species Registry - ACOS 2.1-7 C6 物种注册中心。

管理所有物种的生命周期: 注册、查询、更新、停用。
存储位置: storage/species/species_registry.parquet

Schema (SpeciesProfile):
  species_id, species_name, semantic_label, semantic_description,
  genome_ids (逗号分隔字符串), strategy_type, survival_score, performance_score,
  era_signature, niche_signature, vitality_distribution (JSON字符串),
  niche_distribution (JSON字符串), niche_performance (JSON字符串),
  niche_confidence (JSON字符串),
  birth_date, survival_days, reality_score, active
"""
import json
from datetime import datetime
from typing import Optional

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("species_registry", "trainhub")

# ---------------------------------------------------------------------------
# Schema definition
# ---------------------------------------------------------------------------
REGISTRY_SCHEMA = {
    "species_id": pl.Utf8,
    "species_name": pl.Utf8,
    "semantic_label": pl.Utf8,
    "semantic_description": pl.Utf8,
    "genome_ids": pl.Utf8,
    "strategy_type": pl.Utf8,
    "species_type": pl.Utf8,  # discovery | engineered (UEG 统一进化门控)
    "survival_score": pl.Float64,
    "performance_score": pl.Float64,
    "era_signature": pl.Utf8,
    "niche_signature": pl.Utf8,
    "vitality_distribution": pl.Utf8,
    "niche_distribution": pl.Utf8,  # JSON: {niche_signature: performance_score}
    "niche_performance": pl.Utf8,   # JSON: {niche_signature: fitness_score}
    "niche_confidence": pl.Utf8,    # JSON: {niche_signature: confidence_score}
    "birth_date": pl.Utf8,
    "survival_days": pl.Int32,
    "reality_score": pl.Float64,
    "alpha_score": pl.Float64,
    "active": pl.Boolean,
}

# Columns that were added in schema migrations
_MIGRATION_V2_COLUMNS = {"reality_score", "semantic_label", "semantic_description", "alpha_score"}


class SpeciesRegistry:
    """ACOS 2.1-6 物种注册中心。

    追踪所有物种的注册、状态变更和生命周期。
    """

    _REGISTRY_FILE = "species_registry.parquet"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def register(cls, species_data: dict) -> str:
        """注册一个新物种。

        Args:
            species_data: 物种数据字典，需包含必要字段。
                          缺失字段将使用默认值填充。

        Returns:
            注册的 species_id。
        """
        species_id = species_data.get("species_id", "")
        if not species_id:
            # Auto-generate species_id
            existing = cls.load()
            next_num = existing.height + 1 if not existing.is_empty() else 1
            species_id = f"SP_{next_num:03d}"

        # Fill defaults
        row = {
            "species_id": species_id,
            "species_name": species_data.get("species_name", ""),
            "semantic_label": species_data.get("semantic_label", ""),
            "semantic_description": species_data.get("semantic_description", ""),
            "genome_ids": species_data.get("genome_ids", ""),
            "strategy_type": species_data.get("strategy_type", "Citizen"),
            "species_type": species_data.get("species_type", "engineered"),
            "survival_score": species_data.get("survival_score", 0.0),
            "performance_score": species_data.get("performance_score", 0.0),
            "era_signature": species_data.get("era_signature", ""),
            "niche_signature": species_data.get("niche_signature", ""),
            "vitality_distribution": species_data.get("vitality_distribution", "{}"),
            "niche_distribution": species_data.get("niche_distribution", "{}"),
            "niche_performance": species_data.get("niche_performance", "{}"),
            "niche_confidence": species_data.get("niche_confidence", "{}"),
            "birth_date": species_data.get("birth_date", datetime.now().strftime("%Y-%m-%d")),
            "survival_days": species_data.get("survival_days", 0),
            "reality_score": species_data.get("reality_score", 0.0),
            "alpha_score": species_data.get("alpha_score", 0.0),
            "active": species_data.get("active", True),
        }

        # Ensure JSON fields are strings
        if isinstance(row["vitality_distribution"], dict):
            row["vitality_distribution"] = json.dumps(
                row["vitality_distribution"], ensure_ascii=False
            )
        if isinstance(row["niche_distribution"], dict):
            row["niche_distribution"] = json.dumps(
                row["niche_distribution"], ensure_ascii=False
            )
        if isinstance(row["niche_performance"], dict):
            row["niche_performance"] = json.dumps(
                row["niche_performance"], ensure_ascii=False
            )
        if isinstance(row["niche_confidence"], dict):
            row["niche_confidence"] = json.dumps(
                row["niche_confidence"], ensure_ascii=False
            )

        # Ensure genome_ids is a comma-separated string
        if isinstance(row["genome_ids"], list):
            row["genome_ids"] = ",".join(row["genome_ids"])

        existing = cls.load()

        # Check for duplicate
        if not existing.is_empty() and species_id in existing["species_id"].to_list():
            logger.warning(f"Species {species_id} already registered, updating instead")
            cls._update_existing(existing, species_id, row)
            return species_id

        new_row = pl.DataFrame([row], schema=REGISTRY_SCHEMA)
        combined = pl.concat([existing, new_row]) if not existing.is_empty() else new_row
        cls.save(combined)

        logger.info(f"Registered species: {species_id} ({row['strategy_type']})")
        return species_id

    @classmethod
    def load(cls) -> pl.DataFrame:
        """加载所有物种。

        Returns:
            物种DataFrame，文件不存在时返回空DataFrame。
        """
        path = PathGuard.get_species_path(cls._REGISTRY_FILE)
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=REGISTRY_SCHEMA)

        df = PathGuard.read_parquet(path)
        df = cls._migrate_schema(df)
        return df

    @classmethod
    def save(cls, df: pl.DataFrame) -> None:
        """保存物种DataFrame。

        Args:
            df: 物种DataFrame。
        """
        path = PathGuard.get_species_path(cls._REGISTRY_FILE)
        PathGuard.write_parquet(df, path)
        logger.info(f"Species registry saved: {df.height} species -> {path}")

    @classmethod
    def get_active(cls) -> pl.DataFrame:
        """获取所有活跃物种。

        Returns:
            活跃物种DataFrame。
        """
        df = cls.load()
        if df.is_empty():
            return df
        return df.filter(pl.col("active") == True)  # noqa: E712

    @classmethod
    def list_by_type(cls, strategy_type: str) -> pl.DataFrame:
        """按策略类型列出物种。

        Args:
            strategy_type: 策略类型 (Guardian/Hunter/Citizen/Explorer)。

        Returns:
            匹配策略类型的物种DataFrame。
        """
        df = cls.load()
        if df.is_empty():
            return df
        return df.filter(pl.col("strategy_type") == strategy_type)

    @classmethod
    def update_era_signature(cls, species_id: str, era_sig: str) -> None:
        """更新物种的era signature。

        Args:
            species_id: 物种ID。
            era_sig: 新的era signature字符串。
        """
        df = cls.load()
        if df.is_empty():
            logger.warning(f"Registry is empty, cannot update {species_id}")
            return

        if species_id not in df["species_id"].to_list():
            logger.warning(f"Species {species_id} not found in registry")
            return

        df = df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(era_sig))
            .otherwise(pl.col("era_signature"))
            .alias("era_signature")
        )
        cls.save(df)
        logger.info(f"Updated era_signature for {species_id}")

    @classmethod
    def update_vitality_distribution(cls, species_id: str, dist: dict) -> None:
        """更新物种的vitality distribution。

        Args:
            species_id: 物种ID。
            dist: 新的vitality distribution字典。
        """
        df = cls.load()
        if df.is_empty():
            logger.warning(f"Registry is empty, cannot update {species_id}")
            return

        if species_id not in df["species_id"].to_list():
            logger.warning(f"Species {species_id} not found in registry")
            return

        dist_str = json.dumps(dist, ensure_ascii=False) if isinstance(dist, dict) else str(dist)

        df = df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(dist_str))
            .otherwise(pl.col("vitality_distribution"))
            .alias("vitality_distribution")
        )
        cls.save(df)
        logger.info(f"Updated vitality_distribution for {species_id}")

    @classmethod
    def update_niche_portrait(
        cls,
        species_id: str,
        niche_distribution: dict,
        niche_performance: dict,
        niche_confidence: dict,
    ) -> None:
        """更新物种的生态位热力图 (niche portrait)。

        一次性更新三个生态位画像字段: niche_distribution, niche_performance, niche_confidence。

        Args:
            species_id: 物种ID。
            niche_distribution: {niche_signature: performance_score} 字典。
            niche_performance: {niche_signature: fitness_score} 字典。
            niche_confidence: {niche_signature: confidence_score} 字典。
        """
        df = cls.load()
        if df.is_empty():
            logger.warning(f"Registry is empty, cannot update niche portrait for {species_id}")
            return

        if species_id not in df["species_id"].to_list():
            logger.warning(f"Species {species_id} not found in registry")
            return

        dist_str = (
            json.dumps(niche_distribution, ensure_ascii=False)
            if isinstance(niche_distribution, dict)
            else str(niche_distribution)
        )
        perf_str = (
            json.dumps(niche_performance, ensure_ascii=False)
            if isinstance(niche_performance, dict)
            else str(niche_performance)
        )
        conf_str = (
            json.dumps(niche_confidence, ensure_ascii=False)
            if isinstance(niche_confidence, dict)
            else str(niche_confidence)
        )

        df = df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(dist_str))
            .otherwise(pl.col("niche_distribution"))
            .alias("niche_distribution"),
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(perf_str))
            .otherwise(pl.col("niche_performance"))
            .alias("niche_performance"),
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(conf_str))
            .otherwise(pl.col("niche_confidence"))
            .alias("niche_confidence"),
        )
        cls.save(df)
        logger.info(f"Updated niche portrait for {species_id}")

    @classmethod
    def get_niche_performance(cls, species_id: str, niche_signature: str) -> float:
        """查询物种在特定生态位的适应度得分。

        Args:
            species_id: 物种ID。
            niche_signature: 生态位签名。

        Returns:
            该物种在该生态位的 fitness_score，未找到时返回 0.0。
        """
        df = cls.load()
        if df.is_empty():
            return 0.0

        rows = df.filter(pl.col("species_id") == species_id)
        if rows.is_empty():
            logger.warning(f"Species {species_id} not found in registry")
            return 0.0

        niche_perf_str = rows["niche_performance"][0]
        if not niche_perf_str or niche_perf_str == "{}":
            return 0.0

        try:
            niche_perf = json.loads(niche_perf_str)
        except (json.JSONDecodeError, TypeError):
            logger.warning(f"Invalid niche_performance JSON for {species_id}")
            return 0.0

        return float(niche_perf.get(niche_signature, 0.0))

    @classmethod
    def get_species_for_niche(
        cls, niche_signature: str, min_performance: float = 0.3
    ) -> pl.DataFrame:
        """查找在给定生态位中表现良好的所有物种。

        Args:
            niche_signature: 生态位签名。
            min_performance: 最低适应度阈值，默认0.3。

        Returns:
            符合条件的物种DataFrame。
        """
        df = cls.load()
        if df.is_empty():
            return df

        # Parse niche_performance JSON for each row and filter
        results = []
        for row in df.iter_rows(named=True):
            niche_perf_str = row.get("niche_performance", "{}")
            if not niche_perf_str or niche_perf_str == "{}":
                continue
            try:
                niche_perf = json.loads(niche_perf_str)
            except (json.JSONDecodeError, TypeError):
                continue
            score = niche_perf.get(niche_signature, 0.0)
            if score >= min_performance:
                results.append(row)

        if not results:
            return pl.DataFrame(schema=REGISTRY_SCHEMA)

        return pl.DataFrame(results, schema=REGISTRY_SCHEMA)

    @classmethod
    def deactivate(cls, species_id: str) -> None:
        """停用一个物种。

        Args:
            species_id: 物种ID。
        """
        df = cls.load()
        if df.is_empty():
            logger.warning(f"Registry is empty, cannot deactivate {species_id}")
            return

        if species_id not in df["species_id"].to_list():
            logger.warning(f"Species {species_id} not found in registry")
            return

        df = df.with_columns(
            pl.when(pl.col("species_id") == species_id)
            .then(pl.lit(False))
            .otherwise(pl.col("active"))
            .alias("active")
        )
        cls.save(df)
        logger.info(f"Deactivated species: {species_id}")

    @classmethod
    def stats(cls) -> dict:
        """返回物种注册表统计信息。

        Returns:
            包含物种数量、策略分布等统计字典。
        """
        df = cls.load()
        if df.is_empty():
            return {
                "total_species": 0,
                "active_species": 0,
                "inactive_species": 0,
                "strategy_distribution": {},
                "avg_survival_score": 0.0,
                "avg_performance_score": 0.0,
                "avg_reality_score": 0.0,
                "niche_coverage": 0,
                "species_with_niche_portrait": 0,
            }

        active = df.filter(pl.col("active") == True)  # noqa: E712
        inactive_count = df.height - active.height

        strategy_dist = (
            active.group_by("strategy_type")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )

        # Niche coverage: count unique niche signatures across all species
        all_niches = set()
        species_with_portrait = 0
        for row in df.iter_rows(named=True):
            niche_perf_str = row.get("niche_performance", "{}")
            if niche_perf_str and niche_perf_str != "{}":
                try:
                    niche_perf = json.loads(niche_perf_str)
                    if niche_perf:
                        species_with_portrait += 1
                        all_niches.update(niche_perf.keys())
                except (json.JSONDecodeError, TypeError):
                    pass

        return {
            "total_species": df.height,
            "active_species": active.height,
            "inactive_species": inactive_count,
            "strategy_distribution": dict(
                zip(
                    strategy_dist.get("strategy_type", []),
                    strategy_dist.get("count", []),
                )
            ),
            "avg_survival_score": float(active["survival_score"].mean() or 0.0),
            "avg_performance_score": float(active["performance_score"].mean() or 0.0),
            "avg_reality_score": float(active["reality_score"].mean() or 0.0),
            "niche_coverage": len(all_niches),
            "species_with_niche_portrait": species_with_portrait,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @classmethod
    def _update_existing(
        cls, existing: pl.DataFrame, species_id: str, row: dict
    ) -> None:
        """更新已存在的物种记录。"""
        mask = existing["species_id"] == species_id
        idx_list = [i for i, m in enumerate(mask.to_list()) if m]

        if not idx_list:
            return

        for col, val in row.items():
            if col == "species_id":
                continue
            existing = existing.with_columns(
                pl.when(pl.col("species_id") == species_id)
                .then(pl.lit(val))
                .otherwise(pl.col(col))
                .alias(col)
            )

        cls.save(existing)

    @classmethod
    def _migrate_schema(cls, df: pl.DataFrame) -> pl.DataFrame:
        """迁移旧schema到当前schema。

        确保所有必要列存在，缺失列用默认值填充。

        Args:
            df: 可能使用旧schema的DataFrame。

        Returns:
            迁移后的DataFrame。
        """
        if df.is_empty():
            return df

        existing_cols = set(df.columns)

        # Add missing columns with defaults
        defaults = {
            "species_name": "",
            "semantic_label": "",
            "semantic_description": "",
            "genome_ids": "",
            "strategy_type": "Citizen",
            "species_type": "engineered",
            "survival_score": 0.0,
            "performance_score": 0.0,
            "era_signature": "",
            "niche_signature": "",
            "vitality_distribution": "{}",
            "niche_distribution": "{}",
            "niche_performance": "{}",
            "niche_confidence": "{}",
            "birth_date": "",
            "survival_days": 0,
            "reality_score": 0.0,
            "alpha_score": 0.0,
            "active": True,
        }

        for col, default_val in defaults.items():
            if col not in existing_cols:
                df = df.with_columns(pl.lit(default_val).alias(col))

        # Ensure column order matches schema
        ordered_cols = [c for c in REGISTRY_SCHEMA.keys() if c in df.columns]
        df = df.select(ordered_cols)

        return df
