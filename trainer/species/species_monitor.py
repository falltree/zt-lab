"""Species Monitor - ACOS 2.1-6 C6 物种监控器。

监控物种健康状态、灭绝风险、文明组成等。
数据源: storage/species/species_registry.parquet
"""
import json
from datetime import datetime
from typing import Optional

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard
from trainer.species.species_discovery import (
    SpeciesDiscovery,
    STRATEGY_GUARDIAN,
    STRATEGY_HUNTER,
    STRATEGY_CITIZEN,
    STRATEGY_EXPLORER,
    NO_SPECIES,
)
from trainer.species.species_registry import SpeciesRegistry

logger = Logger.get_logger("species_monitor", "trainhub")

# ---------------------------------------------------------------------------
# Health thresholds
# ---------------------------------------------------------------------------
_HEALTHY_SURVIVAL_FLOOR = 0.5
_HEALTHY_PERFORMANCE_FLOOR = 0.3
_HEALTHY_REALITY_FLOOR = 0.3
_EXTINCTION_RISK_SURVIVAL = 0.3
_EXTINCTION_RISK_PERFORMANCE = 0.15
_CRITICAL_SURVIVAL_FLOOR = 0.15

# Strategy type Chinese names
_STRATEGY_CN = {
    STRATEGY_GUARDIAN: "守护者",
    STRATEGY_HUNTER: "猎手",
    STRATEGY_CITIZEN: "公民",
    STRATEGY_EXPLORER: "探索者",
}


class SpeciesMonitor:
    """ACOS 2.1-6 物种监控器。

    提供物种健康检查、灭绝风险检测、文明组成分析等功能。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def health_check(cls, species_id: Optional[str] = None) -> dict:
        """物种健康检查。

        Args:
            species_id: 物种ID，为None时检查所有活跃物种。

        Returns:
            健康检查结果字典。
        """
        registry = SpeciesRegistry.load()

        if registry.is_empty():
            return {"status": "empty", "message": "No species registered"}

        if species_id is not None:
            target = registry.filter(pl.col("species_id") == species_id)
            if target.is_empty():
                return {"status": "not_found", "species_id": species_id}
            return cls._check_single(target.row(0, named=True))

        # Check all active species
        active = registry.filter(pl.col("active") == True)  # noqa: E712
        if active.is_empty():
            return {"status": "no_active", "message": "No active species"}

        results = []
        healthy_count = 0
        warning_count = 0
        critical_count = 0

        for row in active.iter_rows(named=True):
            check = cls._check_single(row)
            results.append(check)
            if check["health"] == "healthy":
                healthy_count += 1
            elif check["health"] == "warning":
                warning_count += 1
            else:
                critical_count += 1

        return {
            "status": "checked",
            "total_active": active.height,
            "healthy": healthy_count,
            "warning": warning_count,
            "critical": critical_count,
            "details": results,
        }

    @classmethod
    def check_extinction_risk(cls) -> dict:
        """检查所有物种的灭绝风险。

        Returns:
            灭绝风险评估结果字典。
        """
        registry = SpeciesRegistry.load()

        if registry.is_empty():
            return {
                "extinction_state": True,
                "state": NO_SPECIES,
                "at_risk_count": 0,
                "critical_count": 0,
                "details": [],
            }

        active = registry.filter(pl.col("active") == True)  # noqa: E712

        if active.is_empty():
            return {
                "extinction_state": True,
                "state": NO_SPECIES,
                "at_risk_count": 0,
                "critical_count": 0,
                "details": [],
            }

        at_risk = []
        critical = []

        for row in active.iter_rows(named=True):
            sv = row.get("survival_score", 0.0) or 0.0
            pv = row.get("performance_score", 0.0) or 0.0
            rs = row.get("reality_score", 0.0) or 0.0

            risk_level = "safe"
            if sv < _CRITICAL_SURVIVAL_FLOOR or (sv < _EXTINCTION_RISK_SURVIVAL and pv < _EXTINCTION_RISK_PERFORMANCE):
                risk_level = "critical"
                critical.append(row["species_id"])
            elif sv < _EXTINCTION_RISK_SURVIVAL or pv < _EXTINCTION_RISK_PERFORMANCE:
                risk_level = "at_risk"
                at_risk.append(row["species_id"])

        # Check global extinction state
        extinction = SpeciesDiscovery.detect_extinction(registry)

        return {
            "extinction_state": extinction,
            "state": NO_SPECIES if extinction else "ACTIVE",
            "at_risk_count": len(at_risk),
            "critical_count": len(critical),
            "at_risk_species": at_risk,
            "critical_species": critical,
        }

    @classmethod
    def get_species_by_type(cls, strategy_type: str) -> list[dict]:
        """按策略类型获取物种列表。

        Args:
            strategy_type: 策略类型 (Guardian/Hunter/Citizen/Explorer)。

        Returns:
            物种字典列表。
        """
        df = SpeciesRegistry.list_by_type(strategy_type)
        if df.is_empty():
            return []
        return [row for row in df.iter_rows(named=True)]

    @classmethod
    def get_civilization_composition(cls) -> dict:
        """获取文明组成 (按策略类型统计)。

        Returns:
            文明组成字典，包含各策略类型的物种数量和比例。
        """
        registry = SpeciesRegistry.load()
        if registry.is_empty():
            return {
                "total": 0,
                "composition": {},
                "dominant_type": None,
                "balance_score": 0.0,
            }

        active = registry.filter(pl.col("active") == True)  # noqa: E712
        if active.is_empty():
            return {
                "total": 0,
                "composition": {},
                "dominant_type": None,
                "balance_score": 0.0,
            }

        total = active.height
        type_counts = (
            active.group_by("strategy_type")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )

        composition = {}
        for st, cnt in zip(
            type_counts.get("strategy_type", []),
            type_counts.get("count", []),
        ):
            composition[st] = {
                "count": cnt,
                "ratio": round(cnt / total, 3),
                "label": _STRATEGY_CN.get(st, st),
            }

        # Dominant type
        dominant = None
        if composition:
            dominant = max(composition, key=lambda k: composition[k]["count"])

        # Balance score: how evenly distributed (1.0 = perfect balance)
        n_types = len(composition)
        if n_types <= 1:
            balance_score = 0.0
        else:
            ideal_ratio = 1.0 / n_types
            deviations = [abs(composition[k]["ratio"] - ideal_ratio) for k in composition]
            balance_score = round(max(0.0, 1.0 - sum(deviations) / 2.0), 3)

        return {
            "total": total,
            "composition": composition,
            "dominant_type": dominant,
            "balance_score": balance_score,
        }

    @classmethod
    def monitor_all(cls) -> dict:
        """完整监控报告。

        Returns:
            包含健康检查、灭绝风险、文明组成的完整报告。
        """
        logger.info("Running full species monitoring ...")

        health = cls.health_check()
        extinction = cls.check_extinction_risk()
        composition = cls.get_civilization_composition()

        # Aggregate stats
        registry = SpeciesRegistry.load()
        registry_stats = SpeciesRegistry.stats()

        report = {
            "timestamp": datetime.now().isoformat(),
            "health_check": health,
            "extinction_risk": extinction,
            "civilization_composition": composition,
            "registry_stats": registry_stats,
        }

        # Log summary
        logger.info(f"  Species: {registry_stats.get('total_species', 0)} total, "
                     f"{registry_stats.get('active_species', 0)} active")
        logger.info(f"  Extinction state: {extinction.get('state', 'UNKNOWN')}")
        logger.info(f"  Balance score: {composition.get('balance_score', 0.0)}")

        if extinction.get("critical_count", 0) > 0:
            logger.warning(
                f"  ⚠️ {extinction['critical_count']} species in critical state: "
                f"{extinction.get('critical_species', [])}"
            )

        return report

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @classmethod
    def _check_single(cls, row: dict) -> dict:
        """检查单个物种的健康状态。

        Args:
            row: 单条物种记录。

        Returns:
            健康检查结果字典。
        """
        species_id = row.get("species_id", "unknown")
        sv = row.get("survival_score", 0.0) or 0.0
        pv = row.get("performance_score", 0.0) or 0.0
        rs = row.get("reality_score", 0.0) or 0.0
        strategy = row.get("strategy_type", "Citizen")

        issues = []

        # Survival check
        if sv < _CRITICAL_SURVIVAL_FLOOR:
            issues.append(f"survival critical ({sv:.3f})")
        elif sv < _EXTINCTION_RISK_SURVIVAL:
            issues.append(f"survival low ({sv:.3f})")

        # Performance check
        if pv < _EXTINCTION_RISK_PERFORMANCE:
            issues.append(f"performance critical ({pv:.3f})")
        elif pv < _HEALTHY_PERFORMANCE_FLOOR:
            issues.append(f"performance low ({pv:.3f})")

        # Reality score check
        if rs < _HEALTHY_REALITY_FLOOR and rs > 0:
            issues.append(f"reality score low ({rs:.3f})")

        # Determine health status
        if sv < _CRITICAL_SURVIVAL_FLOOR or (sv < _EXTINCTION_RISK_SURVIVAL and pv < _EXTINCTION_RISK_PERFORMANCE):
            health = "critical"
        elif sv < _EXTINCTION_RISK_SURVIVAL or pv < _HEALTHY_PERFORMANCE_FLOOR:
            health = "warning"
        elif sv >= _HEALTHY_SURVIVAL_FLOOR and pv >= _HEALTHY_PERFORMANCE_FLOOR:
            health = "healthy"
        else:
            health = "stable"

        return {
            "species_id": species_id,
            "strategy_type": strategy,
            "strategy_label": _STRATEGY_CN.get(strategy, strategy),
            "survival_score": round(sv, 4),
            "performance_score": round(pv, 4),
            "reality_score": round(rs, 4),
            "health": health,
            "issues": issues,
        }
