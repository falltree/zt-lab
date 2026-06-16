"""Niche Registry - ACOS 2.1-7 生态位注册表。

管理生态位的注册、加载、保存、激活/停用等生命周期。

Niche = Regime + Theme + Style + Special
niche_signature = f"{regime}|{theme}|{style}|{special}" 唯一标识一个生态位。

存储: storage/niche/niche_registry.parquet
"""
import polars as pl
from typing import Optional

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("niche_registry", "trainhub")

# ---------------------------------------------------------------------------
# Niche Schema
# ---------------------------------------------------------------------------
NICHE_SCHEMA = {
    "niche_id": pl.Utf8,
    "niche_name": pl.Utf8,
    "niche_signature": pl.Utf8,
    "species_ids": pl.Utf8,
    "regime": pl.Utf8,
    "theme": pl.Utf8,
    "style": pl.Utf8,
    "special": pl.Utf8,
    "fitness": pl.Float64,
    "n_species": pl.Int32,
    "active": pl.Boolean,
}


class NicheRegistry:
    """ACOS 2.1-7 生态位注册表。

    管理生态位的注册、加载、保存、激活/停用等生命周期。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def register(cls, niche_df: pl.DataFrame) -> pl.DataFrame:
        """注册新的生态位到注册表。

        如果 niche_id 已存在则更新，否则追加。

        Args:
            niche_df: 要注册的生态位 DataFrame，必须包含 niche_id 列。

        Returns:
            更新后的完整注册表。
        """
        existing = cls.load()

        # Ensure schema compatibility
        niche_df = cls._migrate_schema(niche_df)

        if existing.is_empty():
            cls.save(niche_df)
            logger.info(f"Registered {niche_df.height} niches (new registry)")
            return niche_df

        # Merge: update existing, append new
        existing_ids = set(existing["niche_id"].to_list())
        new_ids = set(niche_df["niche_id"].to_list())

        # Update existing
        update_ids = existing_ids & new_ids
        if update_ids:
            update_mask = pl.col("niche_id").is_in(list(update_ids))
            existing = existing.filter(~update_mask)

        # Combine
        combined = pl.concat([existing, niche_df])

        cls.save(combined)
        logger.info(
            f"Registered niches: {len(new_ids - existing_ids)} new, "
            f"{len(update_ids)} updated, total={combined.height}"
        )
        return combined

    @classmethod
    def load(cls) -> pl.DataFrame:
        """加载生态位注册表。

        Returns:
            生态位注册表 DataFrame，文件不存在时返回空 DataFrame。
        """
        path = PathGuard.get_niche_path("niche_registry.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=NICHE_SCHEMA)
        df = PathGuard.read_parquet(path)
        return cls._migrate_schema(df)

    @classmethod
    def save(cls, registry_df: pl.DataFrame) -> None:
        """保存生态位注册表。

        Args:
            registry_df: 生态位注册表 DataFrame。
        """
        path = PathGuard.get_niche_path("niche_registry.parquet")
        PathGuard.write_parquet(registry_df, path)
        logger.info(f"Niche registry saved: {registry_df.height} niches -> {path}")

    @classmethod
    def get_active(cls) -> pl.DataFrame:
        """获取所有活跃的生态位。

        Returns:
            活跃生态位 DataFrame。
        """
        registry = cls.load()
        if registry.is_empty():
            return registry
        return registry.filter(pl.col("active"))

    @classmethod
    def deactivate(cls, niche_ids: list[str]) -> pl.DataFrame:
        """停用指定的生态位。

        Args:
            niche_ids: 要停用的生态位 ID 列表。

        Returns:
            更新后的注册表。
        """
        registry = cls.load()
        if registry.is_empty():
            logger.warning("Registry is empty, nothing to deactivate")
            return registry

        registry = registry.with_columns(
            pl.when(pl.col("niche_id").is_in(niche_ids))
            .then(pl.lit(False))
            .otherwise(pl.col("active"))
            .alias("active")
        )

        cls.save(registry)
        logger.info(f"Deactivated {len(niche_ids)} niches")
        return registry

    @classmethod
    def get_by_signature(cls, niche_signature: str) -> pl.DataFrame:
        """通过 niche_signature 查找生态位。

        niche_signature 格式: "{regime}|{theme}|{style}|{special}"

        Args:
            niche_signature: 生态位签名。

        Returns:
            匹配的生态位 DataFrame，无匹配时返回空 DataFrame。
        """
        registry = cls.load()
        if registry.is_empty():
            return pl.DataFrame(schema=NICHE_SCHEMA)

        matched = registry.filter(pl.col("niche_signature") == niche_signature)
        if matched.is_empty():
            logger.debug(f"No niche found for signature: {niche_signature}")
        return matched

    @classmethod
    def get_by_regime(cls, regime: str) -> pl.DataFrame:
        """获取指定 Regime 下的所有生态位。

        Args:
            regime: Regime 名称 (bull/bear/range/panic/euphoria)。

        Returns:
            匹配的生态位 DataFrame。
        """
        registry = cls.load()
        if registry.is_empty():
            return pl.DataFrame(schema=NICHE_SCHEMA)

        matched = registry.filter(pl.col("regime") == regime)
        logger.debug(f"Found {matched.height} niches for regime={regime}")
        return matched

    @classmethod
    def update_species_assignment(
        cls, niche_id: str, species_ids: str, n_species: int
    ) -> pl.DataFrame:
        """更新生态位的物种分配。

        Args:
            niche_id: 生态位 ID。
            species_ids: 物种 ID 列表，逗号分隔。
            n_species: 物种数量。

        Returns:
            更新后的注册表。
        """
        registry = cls.load()
        if registry.is_empty():
            logger.warning("Registry is empty, cannot update species assignment")
            return registry

        mask = pl.col("niche_id") == niche_id
        if not registry.filter(mask).height:
            logger.warning(f"Niche {niche_id} not found, cannot update species")
            return registry

        registry = registry.with_columns(
            pl.when(mask)
            .then(pl.lit(species_ids))
            .otherwise(pl.col("species_ids"))
            .alias("species_ids"),
            pl.when(mask)
            .then(pl.lit(n_species))
            .otherwise(pl.col("n_species"))
            .alias("n_species"),
        )

        cls.save(registry)
        logger.info(f"Updated species assignment for niche {niche_id}: {n_species} species")
        return registry

    @classmethod
    def stats(cls) -> dict:
        """返回注册表统计信息。

        Returns:
            包含总数、活跃数、环境分布等统计字典。
        """
        registry = cls.load()
        if registry.is_empty():
            return {
                "total_niches": 0,
                "active_niches": 0,
                "inactive_niches": 0,
                "regime_distribution": {},
                "signature_count": 0,
                "avg_fitness": 0.0,
                "avg_species_per_niche": 0.0,
            }

        active = registry.filter(pl.col("active"))
        inactive_count = registry.height - active.height

        regime_dist = (
            registry.group_by("regime")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )

        signature_count = registry["niche_signature"].n_unique() if "niche_signature" in registry.columns else 0

        return {
            "total_niches": registry.height,
            "active_niches": active.height,
            "inactive_niches": inactive_count,
            "regime_distribution": dict(
                zip(regime_dist.get("regime", []), regime_dist.get("count", []))
            ),
            "signature_count": signature_count,
            "avg_fitness": float(registry["fitness"].mean()) if "fitness" in registry.columns else 0.0,
            "avg_species_per_niche": float(registry["n_species"].mean()) if "n_species" in registry.columns else 0.0,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _migrate_schema(cls, df: pl.DataFrame) -> pl.DataFrame:
        """向后兼容：为缺少新列的旧 DataFrame 补列。

        ACOS 2.1-7 新增: niche_signature, special

        Args:
            df: 原始 DataFrame。

        Returns:
            符合最新 NICHE_SCHEMA 的 DataFrame。
        """
        if df.is_empty():
            return df

        # Add niche_signature if missing
        if "niche_signature" not in df.columns:
            # Build from regime|theme|style|special
            if "special" in df.columns:
                df = df.with_columns(
                    (
                        pl.col("regime").fill_null("") + pl.lit("|")
                        + pl.col("theme").fill_null("") + pl.lit("|")
                        + pl.col("style").fill_null("") + pl.lit("|")
                        + pl.col("special").fill_null("")
                    ).alias("niche_signature")
                )
            else:
                df = df.with_columns(
                    (
                        pl.col("regime").fill_null("") + pl.lit("|")
                        + pl.col("theme").fill_null("") + pl.lit("|")
                        + pl.col("style").fill_null("") + pl.lit("|")
                        + pl.lit("")
                    ).alias("niche_signature")
                )

        # Add special if missing
        if "special" not in df.columns:
            df = df.with_columns(pl.lit("").alias("special"))

        # Ensure column order matches schema
        select_cols = [c for c in NICHE_SCHEMA.keys() if c in df.columns]
        df = df.select(select_cols)

        return df
