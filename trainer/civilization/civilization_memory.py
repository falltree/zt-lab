"""Civilization Memory - ACOS 2.1-7 文明记忆。

管理策略分配的记忆，记录每次分配的策略表现、persistence、reality_weight、final_weight，
用于后续分配优化和 drift 检测。

存储: storage/civilization/memory.parquet
"""
import polars as pl
from typing import Optional
from datetime import datetime

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("civilization_memory", "trainhub")

# ---------------------------------------------------------------------------
# Memory Schema (ACOS 2.1-7 extended)
# ---------------------------------------------------------------------------
MEMORY_SCHEMA = {
    "date": pl.Utf8,
    "strategy": pl.Utf8,
    "alpha": pl.Float64,
    "beta": pl.Float64,
    "successes": pl.Float64,
    "failures": pl.Float64,
    "persistence": pl.Float64,
    "reality_weight": pl.Float64,
    "final_weight": pl.Float64,
}

# ---------------------------------------------------------------------------
# Max records per strategy
# ---------------------------------------------------------------------------
_MAX_RECORDS_PER_STRATEGY = 100


class CivilizationMemory:
    """ACOS 2.1-7 文明记忆。

    管理策略分配的记忆，包含 persistence、reality_weight、final_weight。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def record(
        cls,
        date_str: str,
        strategy: str,
        alpha: float,
        beta_param: float,
        success: float,
        failure: float,
        persistence: float = 1.0,
        reality_weight: float = 1.0,
        final_weight: float = 0.0,
    ) -> None:
        """记录一条策略表现记忆。

        Args:
            date_str: 日期字符串。
            strategy: 策略名称。
            alpha: Beta 分布 alpha 参数。
            beta_param: Beta 分布 beta 参数。
            success: 成功值 (权重)。
            failure: 失败值 (1 - 权重)。
            persistence: 持续性因子 [0, 1]。
            reality_weight: 现实调整权重。
            final_weight: 最终权重 (base × persistence × reality)。
        """
        memory = cls.load()

        new_row = pl.DataFrame([{
            "date": date_str,
            "strategy": strategy,
            "alpha": alpha,
            "beta": beta_param,
            "successes": success,
            "failures": failure,
            "persistence": persistence,
            "reality_weight": reality_weight,
            "final_weight": final_weight,
        }], schema=MEMORY_SCHEMA)

        if memory.is_empty():
            combined = new_row
        else:
            # Ensure schema compatibility
            for col in new_row.columns:
                if col not in memory.columns:
                    memory = memory.with_columns(pl.lit(None).cast(new_row[col].dtype).alias(col))
            for col in memory.columns:
                if col not in new_row.columns:
                    new_row = new_row.with_columns(pl.lit(None).cast(memory[col].dtype).alias(col))
            combined = pl.concat([memory, new_row])

        # Prune: keep only last N records per strategy
        combined = cls._prune_memory(combined)

        cls.save(combined)
        logger.debug(f"Recorded memory: {strategy} on {date_str}")

    @classmethod
    def load(cls) -> pl.DataFrame:
        """加载记忆。

        Returns:
            记忆 DataFrame，文件不存在时返回空 DataFrame。
        """
        path = PathGuard.get_civilization_path("memory.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=MEMORY_SCHEMA)
        memory = PathGuard.read_parquet(path)
        # Ensure all schema columns exist (migration support)
        for col, dtype in MEMORY_SCHEMA.items():
            if col not in memory.columns:
                memory = memory.with_columns(pl.lit(None).cast(dtype).alias(col))
        return memory

    @classmethod
    def save(cls, memory_df: pl.DataFrame) -> None:
        """保存记忆。

        Args:
            memory_df: 记忆 DataFrame。
        """
        path = PathGuard.get_civilization_path("memory.parquet")
        PathGuard.write_parquet(memory_df, path)

    @classmethod
    def get_recent(cls, n: int = 10) -> pl.DataFrame:
        """获取最近 N 条记忆。

        Args:
            n: 返回的记录数。

        Returns:
            最近的记忆 DataFrame。
        """
        memory = cls.load()
        if memory.is_empty():
            return memory

        if "date" in memory.columns:
            memory = memory.sort("date", descending=True)

        return memory.head(n)

    @classmethod
    def get_latest_weights(cls, strategy: str) -> dict:
        """获取指定策略的最新权重信息。

        Args:
            strategy: 策略名称。

        Returns:
            {persistence, reality_weight, final_weight, alpha, beta} 或空字典。
        """
        memory = cls.load()
        if memory.is_empty() or "strategy" not in memory.columns:
            return {}

        strategy_mem = memory.filter(pl.col("strategy") == strategy)
        if strategy_mem.is_empty():
            return {}

        if "date" in strategy_mem.columns:
            strategy_mem = strategy_mem.sort("date", descending=True)

        latest = strategy_mem.head(1)

        result = {}
        for col in ["persistence", "reality_weight", "final_weight", "alpha", "beta"]:
            if col in latest.columns:
                result[col] = float(latest[col][0])

        return result

    @classmethod
    def get_weight_trend(cls, strategy: str, n: int = 10) -> list:
        """获取指定策略最近 N 条权重趋势。

        Args:
            strategy: 策略名称。
            n: 返回的记录数。

        Returns:
            [{date, final_weight, persistence, reality_weight}, ...] 列表。
        """
        memory = cls.load()
        if memory.is_empty() or "strategy" not in memory.columns:
            return []

        strategy_mem = memory.filter(pl.col("strategy") == strategy)
        if strategy_mem.is_empty():
            return []

        if "date" in strategy_mem.columns:
            strategy_mem = strategy_mem.sort("date", descending=True)

        recent = strategy_mem.head(n)

        trend = []
        for row in recent.iter_rows(named=True):
            entry = {}
            if "date" in row:
                entry["date"] = str(row["date"])
            if "final_weight" in row:
                entry["final_weight"] = float(row["final_weight"])
            if "persistence" in row:
                entry["persistence"] = float(row["persistence"])
            if "reality_weight" in row:
                entry["reality_weight"] = float(row["reality_weight"])
            trend.append(entry)

        return trend

    @classmethod
    def clear(cls) -> None:
        """清除所有记忆。"""
        path = PathGuard.get_civilization_path("memory.parquet")
        if PathGuard.exists(path):
            empty = pl.DataFrame(schema=MEMORY_SCHEMA)
            PathGuard.write_parquet(empty, path)
            logger.info("Civilization memory cleared")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _prune_memory(cls, memory: pl.DataFrame) -> pl.DataFrame:
        """修剪记忆，每个策略只保留最近 N 条记录。

        Args:
            memory: 完整记忆 DataFrame。

        Returns:
            修剪后的记忆 DataFrame。
        """
        if memory.is_empty() or "strategy" not in memory.columns:
            return memory

        if memory.height <= _MAX_RECORDS_PER_STRATEGY * 4:
            return memory

        # Keep last N per strategy
        try:
            pruned = (
                memory.sort("date", descending=True)
                .group_by("strategy")
                .map_groups(lambda g: g.head(_MAX_RECORDS_PER_STRATEGY))
            )
            return pruned
        except Exception as e:
            logger.warning(f"Failed to prune memory: {e}")
            return memory
