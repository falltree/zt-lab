"""Ecology Balance Selection - 生态平衡选择。

在选择时考虑生态系统的整体平衡，奖励高熵、低拥挤的个体。"""
from typing import List
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("selection_ecology_balance", "trainhub")


class EcologyBalanceSelection:
    """生态平衡选择器"""

    @classmethod
    def select(cls, population: List[Genome], n: int) -> List[Genome]:
        """选择n个生态平衡较好的个体"""
        if len(population) <= n:
            return list(population)

        # 计算生态适应度 = fitness_score * ecology_bonus
        def ecology_fitness(g: Genome) -> float:
            base = g.fitness_score
            eco = g.ecology_genome
            # 奖励高熵目标、高分散化权重
            bonus = (eco.entropy_target * 0.3 +
                    eco.diversification_weight * 0.3 +
                    (1.0 - eco.crowding_penalty / 2.0) * 0.4)
            return base * (1.0 + bonus * 0.1)

        sorted_pop = sorted(population, key=ecology_fitness, reverse=True)
        return sorted_pop[:n]
