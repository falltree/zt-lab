"""Evolution Allocation - 进化中的Meta分配。"""
from typing import Dict
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("evolution_allocation", "trainhub")


class EvolutionAllocation:
    """进化Meta分配器"""

    @classmethod
    def compute_allocation_score(cls, genome: Genome,
                                  ecology_reports: Dict = None) -> float:
        """计算Meta分配评分"""
        if ecology_reports is None:
            return 0.5

        # 基于生态参数计算分配质量
        eco = genome.ecology_genome

        # 温度适中时分配质量高
        temp_score = 1.0 - abs(eco.allocation_temperature - 1.5) / 3.0

        # 分散化权重适中时质量高
        div_score = min(1.0, eco.diversification_weight)

        return temp_score * 0.5 + div_score * 0.5
