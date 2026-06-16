"""TrainHub Bridge - 连接Evolution与TrainHub。

Genome → Feature Config → TrainHub → Walkforward → Prediction → Fitness
"""
import json
from typing import Dict, Optional
from trainer.ecology.evolution.genome.schema import Genome
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("trainhub_bridge", "trainhub")


class TrainHubBridge:
    """TrainHub桥接器 - Genome → TrainHub"""

    @classmethod
    def genome_to_feature_config(cls, genome: Genome) -> Dict:
        """将Genome转换为feature_config格式"""
        features = {}
        for name, gene in genome.factor_genome.factors.items():
            if gene.enabled:
                features[name] = {
                    "enabled": True,
                    "weight": gene.weight,
                    **gene.params,
                }
            else:
                features[name] = {"enabled": False}

        config = {
            "features": features,
            "cs_method": {
                "rank": genome.cs_genome.rank_method,
                "combine": genome.cs_genome.combine_method,
                "neutralization": genome.cs_genome.neutralization,
            },
            "portfolio": {
                "topk": genome.portfolio_genome.topk,
                "rebalance_days": genome.portfolio_genome.rebalance_days,
            },
        }

        return config

    @classmethod
    def save_feature_config(cls, genome: Genome, path=None) -> None:
        """保存Genome对应的feature_config到文件"""
        config = cls.genome_to_feature_config(genome)

        if path is None:
            path = PathGuard.get_project_root() / "storage" / "evolution" / "genomes" / f"{genome.genome_id}_config.json"

        PathGuard.ensure_dir(path.parent)
        PathGuard.write_bytes(path, json.dumps(config, indent=2, ensure_ascii=False).encode("utf-8"))
        logger.info(f"Feature config saved: {path}")
