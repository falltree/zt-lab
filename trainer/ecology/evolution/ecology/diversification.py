"""Evolution Diversification - 进化分散化。

确保种群中不会出现大量同质Alpha。"""
from typing import List
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("evolution_diversification", "trainhub")


class EvolutionDiversification:
    """进化分散化器"""

    @classmethod
    def compute_diversity_score(cls, genome: Genome, population: List[Genome]) -> float:
        """计算genome在种群中的多样性评分"""
        from trainer.ecology.evolution.ecology.cluster import EvolutionCluster
        return EvolutionCluster.compute_cluster_diversity(genome, population)

    @classmethod
    def enforce_diversity(cls, population: List[Genome], min_diversity: float = 0.3) -> List[Genome]:
        """强制种群多样性，移除过于相似的个体"""
        if len(population) <= 2:
            return population

        # 按fitness排序
        sorted_pop = sorted(population, key=lambda g: g.fitness_score, reverse=True)

        selected = [sorted_pop[0]]

        for genome in sorted_pop[1:]:
            diversity = cls.compute_diversity_score(genome, selected)
            if diversity >= min_diversity:
                selected.append(genome)

        return selected
