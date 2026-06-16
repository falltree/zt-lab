"""Genome Serializer - 基因组序列化/反序列化。

支持JSON和Parquet格式，确保Genome可持久化、可版本化、可回放。
"""
import json
from dataclasses import asdict
from typing import Dict, Any, Optional
from datetime import datetime

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.ecology.evolution.genome.schema import (
    Genome, FactorGenome, CSGenome, PortfolioGenome, EcologyGenome, FactorGene,
    RegimeAwareGenome, DynamicWindowGenome
)

logger = Logger.get_logger("genome_serializer", "trainhub")


class GenomeSerializer:
    """基因组序列化器"""

    @classmethod
    def to_dict(cls, genome: Genome) -> Dict[str, Any]:
        """Genome → dict"""
        return {
            "genome_id": genome.genome_id,
            "generation": genome.generation,
            "parent_ids": genome.parent_ids,
            "created_at": genome.created_at,
            "factor_genome": {
                "factors": {
                    name: {
                        "name": gene.name,
                        "enabled": gene.enabled,
                        "weight": gene.weight,
                        "params": gene.params,
                    }
                    for name, gene in genome.factor_genome.factors.items()
                }
            },
            "cs_genome": {
                "rank_method": genome.cs_genome.rank_method,
                "combine_method": genome.cs_genome.combine_method,
                "neutralization": genome.cs_genome.neutralization,
            },
            "portfolio_genome": {
                "topk": genome.portfolio_genome.topk,
                "rebalance_days": genome.portfolio_genome.rebalance_days,
                "max_position": genome.portfolio_genome.max_position,
                "sector_cap": genome.portfolio_genome.sector_cap,
                "min_liquidity": genome.portfolio_genome.min_liquidity,
                "max_drawdown_stop": genome.portfolio_genome.max_drawdown_stop,
                "rebalance_mode": genome.portfolio_genome.rebalance_mode,
                "concentration_mode": genome.portfolio_genome.concentration_mode,
            },
            "regime_aware_genome": {
                "regime_weights": genome.regime_aware_genome.regime_weights,
                "enabled": genome.regime_aware_genome.enabled,
            },
            "dynamic_window_genome": {
                "regime_params": genome.dynamic_window_genome.regime_params,
                "enabled": genome.dynamic_window_genome.enabled,
            },
            "ecology_genome": {
                "crowding_penalty": genome.ecology_genome.crowding_penalty,
                "entropy_target": genome.ecology_genome.entropy_target,
                "diversification_weight": genome.ecology_genome.diversification_weight,
                "allocation_temperature": genome.ecology_genome.allocation_temperature,
            },
            "fitness_score": genome.fitness_score,
            "fitness_details": genome.fitness_details,
        }

    @classmethod
    def to_json(cls, genome: Genome) -> str:
        """Genome → JSON string"""
        return json.dumps(cls.to_dict(genome), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Genome:
        """dict → Genome"""
        # Build factor genes
        factors = {}
        for name, fdata in data.get("factor_genome", {}).get("factors", {}).items():
            factors[name] = FactorGene(
                name=fdata.get("name", name),
                enabled=fdata.get("enabled", True),
                weight=fdata.get("weight", 1.0),
                params=fdata.get("params", {}),
            )

        # Build sub-genomes
        cs_data = data.get("cs_genome", {})
        port_data = data.get("portfolio_genome", {})
        eco_data = data.get("ecology_genome", {})
        regime_aware_data = data.get("regime_aware_genome", {})
        dynamic_window_data = data.get("dynamic_window_genome", {})

        return Genome(
            genome_id=data.get("genome_id", ""),
            generation=data.get("generation", 0),
            parent_ids=data.get("parent_ids", []),
            created_at=data.get("created_at", ""),
            factor_genome=FactorGenome(factors=factors),
            cs_genome=CSGenome(
                rank_method=cs_data.get("rank_method", "zscore"),
                combine_method=cs_data.get("combine_method", "weighted_sum"),
                neutralization=cs_data.get("neutralization", "none"),
            ),
            portfolio_genome=PortfolioGenome(
                topk=port_data.get("topk", 50),
                rebalance_days=port_data.get("rebalance_days", 5),
                max_position=port_data.get("max_position", 0.03),
                sector_cap=port_data.get("sector_cap", 0.20),
                min_liquidity=port_data.get("min_liquidity", 0.0),
                max_drawdown_stop=port_data.get("max_drawdown_stop", 0.15),
                rebalance_mode=port_data.get("rebalance_mode", "fixed"),
                concentration_mode=port_data.get("concentration_mode", "equal_weight"),
            ),
            regime_aware_genome=RegimeAwareGenome(
                regime_weights=regime_aware_data.get("regime_weights", {}),
                enabled=regime_aware_data.get("enabled", False),
            ),
            dynamic_window_genome=DynamicWindowGenome(
                regime_params=dynamic_window_data.get("regime_params", {}),
                enabled=dynamic_window_data.get("enabled", False),
            ),
            ecology_genome=EcologyGenome(
                crowding_penalty=eco_data.get("crowding_penalty", 0.7),
                entropy_target=eco_data.get("entropy_target", 0.5),
                diversification_weight=eco_data.get("diversification_weight", 0.8),
                allocation_temperature=eco_data.get("allocation_temperature", 1.2),
            ),
            fitness_score=data.get("fitness_score", 0.0),
            fitness_details=data.get("fitness_details", {}),
        )

    @classmethod
    def from_json(cls, json_str: str) -> Genome:
        """JSON string → Genome"""
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def save(cls, genome: Genome, path) -> None:
        """保存Genome到JSON文件"""
        PathGuard.ensure_dir(path.parent if hasattr(path, 'parent') else path)
        json_str = cls.to_json(genome)
        PathGuard.write_bytes(path, json_str.encode("utf-8"))
        logger.debug(f"Genome saved: {genome.genome_id} → {path}")

    @classmethod
    def load(cls, path) -> Genome:
        """从JSON文件加载Genome"""
        json_str = PathGuard.read_bytes(path).decode("utf-8")
        return cls.from_json(json_str)
