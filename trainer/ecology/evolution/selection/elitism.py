"""Elitism Selection - 精英保留选择。"""
from typing import List
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from core.logger import Logger

logger = Logger.get_logger("selection_elitism", "trainhub")


class ElitismSelection:
    """精英保留选择器"""

    ELITE_RATIO = 0.05

    @classmethod
    def select(cls, population: List[Genome]) -> List[Genome]:
        """选择精英个体（深拷贝，不参与交叉变异）"""
        n_elites = max(1, int(len(population) * cls.ELITE_RATIO))
        sorted_pop = sorted(population, key=lambda g: g.fitness_score, reverse=True)
        return [GenomeSerializer.from_dict(GenomeSerializer.to_dict(g)) for g in sorted_pop[:n_elites]]
