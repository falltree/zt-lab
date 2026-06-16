"""
Genome Registry - ACOS 2.1-5 基因组注册中心

管理所有Genome的生命周期: 注册、查询、更新、淘汰。
存储位置: storage/genome/genome_registry.parquet

Schema (21 fields):
  genome_id, source_factor, genome_type, expression, complexity,
  birth_date, fitness_score, status, generation, parent_genome,
  species_id, combo_event_id, context_signature,
  theme_context, style_context, cap_context, regime_context,
  semantic_label, semantic_description,
  survival_score, performance_score
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("genome_registry", "trainhub")

# ------------------------------------------------------------------
# Schema definition
# ------------------------------------------------------------------

_SCHEMA: dict[str, pl.DataType] = {
    "genome_id": pl.Utf8,
    "source_factor": pl.Utf8,
    "genome_type": pl.Utf8,
    "expression": pl.Utf8,
    "complexity": pl.Int8,
    "birth_date": pl.Utf8,
    "fitness_score": pl.Float64,
    "status": pl.Utf8,
    "generation": pl.Int32,
    "parent_genome": pl.Utf8,
    "species_id": pl.Utf8,
    "combo_event_id": pl.Utf8,
    "context_signature": pl.Utf8,
    "theme_context": pl.Utf8,
    "style_context": pl.Utf8,
    "cap_context": pl.Utf8,
    "regime_context": pl.Utf8,
    "semantic_label": pl.Utf8,
    "semantic_description": pl.Utf8,
    "survival_score": pl.Float64,
    "performance_score": pl.Float64,
}

_VALID_GENOME_TYPES = {
    "primitive", "derived", "contextual", "cross",
    "composite", "event", "combo_event",
}

_VALID_STATUSES = {"active", "dead", "dormant"}

_DEFAULTS: dict[str, object] = {
    "source_factor": "",
    "genome_type": "primitive",
    "expression": "",
    "complexity": 1,
    "birth_date": "",
    "fitness_score": 0.0,
    "status": "active",
    "generation": 0,
    "parent_genome": "",
    "species_id": "",
    "combo_event_id": "",
    "context_signature": "",
    "theme_context": "",
    "style_context": "",
    "cap_context": "",
    "regime_context": "",
    "semantic_label": "",
    "semantic_description": "",
    "survival_score": 0.0,
    "performance_score": 0.0,
}


class GenomeRegistry:
    """ACOS 2.1-5 Genome Registry — 基因组注册中心"""

    _FILENAME = "genome_registry.parquet"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, genome_data: dict) -> str:
        """Register a genome and return its genome_id.

        Args:
            genome_data: Dict with genome fields.  ``genome_id`` is optional;
                if omitted a new one is auto-generated.

        Returns:
            The genome_id (existing or newly generated).
        """
        df = self.load()

        # Auto-generate genome_id if missing
        if "genome_id" not in genome_data or not genome_data["genome_id"]:
            next_id = self._next_id(df)
            genome_data["genome_id"] = next_id

        # Validate genome_type
        gtype = genome_data.get("genome_type", "primitive")
        if gtype not in _VALID_GENOME_TYPES:
            logger.error(f"Invalid genome_type '{gtype}', defaulting to 'primitive'")
            genome_data["genome_type"] = "primitive"

        # Validate status
        status = genome_data.get("status", "active")
        if status not in _VALID_STATUSES:
            logger.error(f"Invalid status '{status}', defaulting to 'active'")
            genome_data["status"] = "active"

        # Set birth_date
        if "birth_date" not in genome_data or not genome_data["birth_date"]:
            genome_data["birth_date"] = date.today().isoformat()

        # Fill defaults for missing fields
        for key, default in _DEFAULTS.items():
            genome_data.setdefault(key, default)

        # Build single-row DataFrame with correct schema
        row = {col: [genome_data.get(col, _DEFAULTS.get(col, ""))] for col in _SCHEMA}
        new_row = pl.DataFrame(row, schema=_SCHEMA)

        if df.is_empty():
            df = new_row
        else:
            # Check duplicate
            gid = genome_data["genome_id"]
            if df.filter(pl.col("genome_id") == gid).height > 0:
                logger.warning(f"Genome {gid} already registered, skipping")
                return gid
            df = pl.concat([df, new_row], how="diagonal_relaxed")

        self.save(df)
        logger.info(f"Registered genome: {genome_data['genome_id']} (type={genome_data['genome_type']})")
        return genome_data["genome_id"]

    def load(self) -> pl.DataFrame:
        """Load all genomes from parquet.

        Returns:
            DataFrame with full genome schema.  Empty DataFrame with correct
            schema if no data exists.
        """
        path = PathGuard.get_genome_path(self._FILENAME)
        if PathGuard.exists(path):
            df = PathGuard.read_parquet(path)
            df = self._migrate_schema(df)
            return df
        return pl.DataFrame(schema=_SCHEMA)

    def save(self, df: pl.DataFrame) -> None:
        """Save genomes to parquet.

        Args:
            df: DataFrame conforming to genome schema.
        """
        path = PathGuard.get_genome_path(self._FILENAME)
        PathGuard.write_parquet(df, path)
        logger.info(f"Saved {df.height} genomes to {path}")

    def get_active(self) -> pl.DataFrame:
        """Get all active genomes.

        Returns:
            DataFrame filtered to status == 'active'.
        """
        df = self.load()
        if df.is_empty():
            return df
        return df.filter(pl.col("status") == "active")

    def update_fitness(self, genome_id: str, fitness: float) -> None:
        """Update the fitness_score of a genome.

        Args:
            genome_id: Genome to update.
            fitness: New fitness score.
        """
        df = self.load()
        if df.is_empty():
            logger.warning("Registry is empty, cannot update fitness")
            return
        df = df.with_columns(
            pl.when(pl.col("genome_id") == genome_id)
            .then(pl.lit(fitness))
            .otherwise(pl.col("fitness_score"))
            .alias("fitness_score")
        )
        self.save(df)
        logger.info(f"Updated fitness for {genome_id}: {fitness:.4f}")

    def update_dual_scores(
        self, genome_id: str, survival_score: float, performance_score: float
    ) -> None:
        """Update ACOS 2.1-6 dual vitality scores.

        Args:
            genome_id: Genome to update.
            survival_score: Survival Vitality (0-1).
            performance_score: Performance Vitality (0-1).
        """
        df = self.load()
        if df.is_empty():
            logger.warning("Registry is empty, cannot update dual scores")
            return
        df = df.with_columns([
            pl.when(pl.col("genome_id") == genome_id)
            .then(pl.lit(survival_score))
            .otherwise(pl.col("survival_score"))
            .alias("survival_score"),
            pl.when(pl.col("genome_id") == genome_id)
            .then(pl.lit(performance_score))
            .otherwise(pl.col("performance_score"))
            .alias("performance_score"),
        ])
        self.save(df)
        logger.info(
            f"Updated dual scores for {genome_id}: "
            f"SV={survival_score:.4f}, PV={performance_score:.4f}"
        )

    def deactivate(self, genome_id: str) -> None:
        """Deactivate a genome (set status to 'dead').

        Args:
            genome_id: Genome to deactivate.
        """
        df = self.load()
        if df.is_empty():
            logger.warning("Registry is empty, cannot deactivate")
            return
        df = df.with_columns(
            pl.when(pl.col("genome_id") == genome_id)
            .then(pl.lit("dead"))
            .otherwise(pl.col("status"))
            .alias("status")
        )
        self.save(df)
        logger.info(f"Deactivated genome: {genome_id}")

    def stats(self) -> dict:
        """Return registry statistics.

        Returns:
            Dict with counts, averages, and breakdowns.
        """
        df = self.load()
        if df.is_empty():
            return {
                "total": 0,
                "active": 0,
                "dead": 0,
                "dormant": 0,
                "by_type": {},
                "avg_fitness": 0.0,
                "avg_survival_score": 0.0,
                "avg_performance_score": 0.0,
                "max_generation": 0,
            }

        result: dict = {
            "total": df.height,
            "active": df.filter(pl.col("status") == "active").height,
            "dead": df.filter(pl.col("status") == "dead").height,
            "dormant": df.filter(pl.col("status") == "dormant").height,
            "by_type": {},
            "avg_fitness": 0.0,
            "avg_survival_score": 0.0,
            "avg_performance_score": 0.0,
            "max_generation": 0,
        }

        # Breakdown by genome_type
        if "genome_type" in df.columns:
            type_counts = df.group_by("genome_type").agg(pl.len().alias("count"))
            for row in type_counts.iter_rows(named=True):
                result["by_type"][row["genome_type"]] = row["count"]

        # Averages
        if "fitness_score" in df.columns:
            val = df.select(pl.col("fitness_score").mean()).item()
            result["avg_fitness"] = float(val) if val is not None else 0.0
        if "survival_score" in df.columns:
            val = df.select(pl.col("survival_score").mean()).item()
            result["avg_survival_score"] = float(val) if val is not None else 0.0
        if "performance_score" in df.columns:
            val = df.select(pl.col("performance_score").mean()).item()
            result["avg_performance_score"] = float(val) if val is not None else 0.0
        if "generation" in df.columns:
            val = df.select(pl.col("generation").max()).item()
            result["max_generation"] = int(val) if val is not None else 0

        return result

    # ------------------------------------------------------------------
    # Schema migration
    # ------------------------------------------------------------------

    def _migrate_schema(self, df: pl.DataFrame) -> pl.DataFrame:
        """Migrate old schema to current schema by filling missing columns.

        Args:
            df: DataFrame potentially missing new columns.

        Returns:
            DataFrame with all 21 schema columns present.
        """
        existing = set(df.columns)
        for col, dtype in _SCHEMA.items():
            if col not in existing:
                default = _DEFAULTS.get(col, "")
                if isinstance(default, float):
                    df = df.with_columns(pl.lit(default).cast(dtype).alias(col))
                elif isinstance(default, int):
                    df = df.with_columns(pl.lit(default).cast(dtype).alias(col))
                else:
                    df = df.with_columns(pl.lit(str(default)).cast(dtype).alias(col))
        # Ensure column order matches schema
        ordered_cols = [c for c in _SCHEMA if c in df.columns]
        return df.select(ordered_cols)

    # ------------------------------------------------------------------
    # ID generation
    # ------------------------------------------------------------------

    @staticmethod
    def _next_id(df: pl.DataFrame) -> str:
        """Generate the next genome_id in G0000001 format.

        Args:
            df: Current registry DataFrame.

        Returns:
            Next genome_id string.
        """
        if df.is_empty() or "genome_id" not in df.columns:
            return "G0000001"

        ids = df.select("genome_id").to_series().to_list()
        max_num = 0
        for gid in ids:
            if gid.startswith("G") and gid[1:].isdigit():
                num = int(gid[1:])
                if num > max_num:
                    max_num = num
        return f"G{max_num + 1:07d}"
