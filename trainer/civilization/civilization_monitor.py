"""Civilization Monitor - ACOS 2.1-7 文明监控。

监控文明整体状态，检查健康度，查看活跃物种和分配历史。
新增: reality drift 检查、文明组成分析、进化触发检测。

数据源: storage/civilization/allocation_history.parquet, storage/species/species_registry.parquet,
        storage/civilization/memory.parquet
"""
import json
import polars as pl
from typing import Optional

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("civilization_monitor", "trainhub")


class CivilizationMonitor:
    """ACOS 2.1-7 文明监控。

    监控文明整体状态，检查健康度，查看活跃物种和分配历史。
    新增: check_drift, get_civilization_composition, check_evolution_trigger。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def status(cls) -> dict:
        """获取文明整体状态。

        Returns:
            包含物种数、生态位数、最新分配、健康状态等信息的字典。
        """
        species_df = cls._load_species()
        niche_df = cls._load_niches()
        latest_allocation = cls._get_latest_allocation()

        # Species stats
        n_species = species_df.height if not species_df.is_empty() else 0
        n_active_species = 0
        if not species_df.is_empty() and "active" in species_df.columns:
            n_active_species = species_df.filter(pl.col("active")).height

        # Niche stats
        n_niches = niche_df.height if not niche_df.is_empty() else 0
        n_active_niches = 0
        if not niche_df.is_empty() and "active" in niche_df.columns:
            n_active_niches = niche_df.filter(pl.col("active")).height

        # Latest allocation info
        allocation_info = {}
        if latest_allocation is not None:
            allocation_info = {
                "date": str(latest_allocation.get("date", "")),
                "regime": str(latest_allocation.get("market_regime", "")),
                "niche_signature": str(latest_allocation.get("niche_signature", "")),
                "extinction": bool(latest_allocation.get("extinction", False)),
                "confidence": float(latest_allocation.get("confidence", 0.0)),
            }

        # Health check
        health = cls.check_health()

        # Civilization composition
        composition = cls.get_civilization_composition()

        return {
            "species": {
                "total": n_species,
                "active": n_active_species,
            },
            "niches": {
                "total": n_niches,
                "active": n_active_niches,
            },
            "latest_allocation": allocation_info,
            "health": health,
            "composition": composition,
        }

    @classmethod
    def check_health(cls) -> dict:
        """检查文明健康状态。

        Returns:
            包含 status 和 issues 列表的字典。
        """
        issues = []

        # Check 1: Species availability
        species_df = cls._load_species()
        if species_df.is_empty():
            issues.append("No species registered")
        elif "active" in species_df.columns:
            active = species_df.filter(pl.col("active"))
            if active.is_empty():
                issues.append("No active species")
            elif active.height < 3:
                issues.append(f"Too few active species: {active.height}")

        # Check 2: Niche coverage
        niche_df = cls._load_niches()
        if niche_df.is_empty():
            issues.append("No niches discovered")
        elif "active" in niche_df.columns:
            active_niches = niche_df.filter(pl.col("active"))
            if active_niches.height < 5:
                issues.append(f"Too few active niches: {active_niches.height}")

        # Check 3: Allocation freshness
        latest = cls._get_latest_allocation()
        if latest is None:
            issues.append("No allocation history")
        else:
            if latest.get("extinction", False):
                issues.append("Latest allocation is in extinction mode")
            confidence = float(latest.get("confidence", 0.0))
            if confidence < 0.3:
                issues.append(f"Low allocation confidence: {confidence:.3f}")

        # Check 4: Memory availability
        memory_path = PathGuard.get_civilization_path("memory.parquet")
        if not PathGuard.exists(memory_path):
            issues.append("No allocation memory")

        # Check 5: Reality drift
        drift = cls.check_drift()
        if drift.get("drift_detected", False):
            issues.append(f"Reality drift detected: {drift.get('summary', '')}")

        status = "healthy" if not issues else "warning"
        if any("extinction" in i or "No species" in i for i in issues):
            status = "critical"

        if status != "healthy":
            logger.warning(f"Civilization health: {status}, issues={issues}")
        else:
            logger.info(f"Civilization health: {status}")

        return {
            "status": status,
            "issues": issues,
        }

    @classmethod
    def get_active_species(cls) -> pl.DataFrame:
        """获取所有活跃物种。

        Returns:
            活跃物种 DataFrame。
        """
        species_df = cls._load_species()
        if species_df.is_empty():
            return species_df
        if "active" in species_df.columns:
            return species_df.filter(pl.col("active"))
        return species_df

    @classmethod
    def get_allocation_history(cls, n: int = 30) -> pl.DataFrame:
        """获取最近 N 次分配历史。

        Args:
            n: 返回的记录数。

        Returns:
            分配历史 DataFrame。
        """
        path = PathGuard.get_civilization_path("allocation_history.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame()

        history = PathGuard.read_parquet(path)
        if history.is_empty():
            return history

        if "date" in history.columns:
            history = history.sort("date", descending=True)

        return history.head(n)

    @classmethod
    def check_drift(cls) -> dict:
        """检查 reality drift 跨所有物种。

        比较最近的 reality_weight 与历史均值，检测策略表现是否偏离。
        Drift = |current_reality - avg_historical_reality| > threshold

        Returns:
            {drift_detected, details: {strategy: {current, historical, drift}}, summary}
        """
        memory_path = PathGuard.get_civilization_path("memory.parquet")
        if not PathGuard.exists(memory_path):
            return {"drift_detected": False, "details": {}, "summary": ""}

        memory = PathGuard.read_parquet(memory_path)
        if memory.is_empty() or "strategy" not in memory.columns:
            return {"drift_detected": False, "details": {}, "summary": ""}

        # Ensure required columns exist
        if "reality_weight" not in memory.columns:
            return {"drift_detected": False, "details": {}, "summary": "No reality_weight in memory"}

        if "date" in memory.columns:
            memory = memory.sort("date", descending=True)

        drift_threshold = 0.3
        details = {}
        drift_detected = False
        drift_strategies = []

        for strategy in memory["strategy"].unique().to_list():
            strategy_mem = memory.filter(pl.col("strategy") == strategy)
            if strategy_mem.height < 3:
                continue

            # Current: latest record
            current_reality = float(strategy_mem["reality_weight"][0])

            # Historical: average of previous records
            historical_reality = float(strategy_mem["reality_weight"][1:].mean())

            drift_val = abs(current_reality - historical_reality)
            details[strategy] = {
                "current": round(current_reality, 4),
                "historical": round(historical_reality, 4),
                "drift": round(drift_val, 4),
            }

            if drift_val > drift_threshold:
                drift_detected = True
                drift_strategies.append(strategy)

        summary = ""
        if drift_detected:
            summary = f"Drift in {', '.join(drift_strategies)}"
            logger.warning(f"Reality drift detected: {summary}")

        return {
            "drift_detected": drift_detected,
            "details": details,
            "summary": summary,
        }

    @classmethod
    def get_civilization_composition(cls) -> dict:
        """获取策略类型分布。

        Returns:
            {strategy_type: {count, pct, avg_fitness, avg_reality_weight}}
        """
        species_df = cls._load_species()
        if species_df.is_empty():
            return {}

        # Filter active
        if "active" in species_df.columns:
            active = species_df.filter(pl.col("active"))
        else:
            active = species_df

        if active.is_empty():
            return {}

        total = active.height
        composition = {}

        if "strategy_type" not in active.columns:
            return {"unknown": {"count": total, "pct": 1.0}}

        # Group by strategy_type
        grouped = active.group_by("strategy_type").agg([
            pl.len().alias("count"),
            pl.col("fitness").mean().alias("avg_fitness") if "fitness" in active.columns else pl.lit(0.0).alias("avg_fitness"),
        ])

        # Load memory for reality_weight
        memory_path = PathGuard.get_civilization_path("memory.parquet")
        latest_reality: dict[str, float] = {}
        if PathGuard.exists(memory_path):
            memory = PathGuard.read_parquet(memory_path)
            if not memory.is_empty() and "strategy" in memory.columns and "reality_weight" in memory.columns:
                if "date" in memory.columns:
                    memory = memory.sort("date", descending=True)
                for strategy in memory["strategy"].unique().to_list():
                    strat_mem = memory.filter(pl.col("strategy") == strategy)
                    if not strat_mem.is_empty():
                        latest_reality[strategy] = float(strat_mem["reality_weight"][0])

        for row in grouped.iter_rows(named=True):
            st = row["strategy_type"]
            count = int(row["count"])
            avg_fitness = float(row.get("avg_fitness", 0.0))
            composition[st] = {
                "count": count,
                "pct": round(count / total, 4),
                "avg_fitness": round(avg_fitness, 4),
                "avg_reality_weight": round(latest_reality.get(st, 1.0), 4),
            }

        return composition

    @classmethod
    def check_evolution_trigger(cls) -> dict:
        """检查是否应触发进化。

        触发条件:
        1. 所有策略 reality_weight < 0.8 (整体表现差)
        2. 连续 N 天 extinction (文明崩溃)
        3. 单一策略占比 > 80% (多样性丧失)

        Returns:
            {triggered, reason, details}
        """
        triggered = False
        reason = ""
        details = {}

        # Check 1: Overall reality performance
        composition = cls.get_civilization_composition()
        if composition:
            all_low = all(
                v.get("avg_reality_weight", 1.0) < 0.8
                for v in composition.values()
            )
            if all_low and len(composition) > 0:
                triggered = True
                reason = "All strategies have low reality_weight (< 0.8)"
                details["low_reality"] = {
                    k: v.get("avg_reality_weight", 1.0) for k, v in composition.items()
                }

        # Check 2: Consecutive extinction
        path = PathGuard.get_civilization_path("allocation_history.parquet")
        if PathGuard.exists(path):
            history = PathGuard.read_parquet(path)
            if not history.is_empty() and "extinction" in history.columns:
                if "date" in history.columns:
                    history = history.sort("date", descending=True)
                recent = history.head(5)
                extinction_count = recent.filter(pl.col("extinction")).height
                if extinction_count >= 3:
                    triggered = True
                    reason = f"Extinction in {extinction_count} of last 5 allocations"
                    details["extinction_count"] = extinction_count

        # Check 3: Diversity loss
        if composition:
            for st, info in composition.items():
                if info["pct"] > 0.8:
                    triggered = True
                    reason = f"Strategy {st} dominates ({info['pct']:.1%}), diversity lost"
                    details["dominant_strategy"] = st
                    details["dominant_pct"] = info["pct"]
                    break

        if triggered:
            logger.warning(f"Evolution trigger: {reason}")
        else:
            logger.info("No evolution trigger")

        return {
            "triggered": triggered,
            "reason": reason,
            "details": details,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_species(cls) -> pl.DataFrame:
        """加载 Species Registry。"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame()
        return PathGuard.read_parquet(path)

    @classmethod
    def _load_niches(cls) -> pl.DataFrame:
        """加载 Niche Registry。"""
        path = PathGuard.get_niche_path("niche_registry.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame()
        return PathGuard.read_parquet(path)

    @classmethod
    def _get_latest_allocation(cls) -> Optional[dict]:
        """获取最新分配记录。

        Returns:
            最新分配记录字典，或 None。
        """
        path = PathGuard.get_civilization_path("allocation_history.parquet")
        if not PathGuard.exists(path):
            return None

        history = PathGuard.read_parquet(path)
        if history.is_empty():
            return None

        if "date" in history.columns:
            history = history.sort("date", descending=True)

        latest = history.head(1)
        return latest.row(0, named=True)
