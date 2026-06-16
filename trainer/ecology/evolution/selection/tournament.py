"""Tournament Selection - 锦标赛选择。"""
import random
from typing import List
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("selection_tournament", "trainhub")


class TournamentSelection:
    """锦标赛选择器"""

    TOURNAMENT_SIZE = 3

    @classmethod
    def select(cls, population: List[Genome], n: int, tournament_size: int = 3) -> List[Genome]:
        """锦标赛选择n个个体"""
        selected = []
        for _ in range(n):
            contestants = random.sample(population, min(tournament_size, len(population)))
            winner = max(contestants, key=lambda g: g.fitness_score)
            selected.append(winner)
        return selected
