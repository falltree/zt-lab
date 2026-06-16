"""Elites - 精英保留机制。

每代保留top EliteRatio的个体，不经过交叉与变异。"""
from typing import List
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from core.logger import Logger

logger = Logger.get_logger("elites", "trainhub")


class ElitePreserver:
    """精英保留器"""

    ELITE_RATIO = 0.05  # 5%精英保留

    @classmethod
    def select_elites(cls, population: List[Genome]) -> List[Genome]:
        """选择精英个体（深拷贝）"""
        n_elites = max(1, int(len(population) * cls.ELITE_RATIO))
        sorted_pop = sorted(population, key=lambda g: g.fitness_score, reverse=True)

        elites = []
        for genome in sorted_pop[:n_elites]:
            # Deep copy
            elite = GenomeSerializer.from_dict(GenomeSerializer.to_dict(genome))
            elites.append(elite)

        logger.debug(f"Selected {len(elites)} elites from population of {len(population)}")
        return elites
