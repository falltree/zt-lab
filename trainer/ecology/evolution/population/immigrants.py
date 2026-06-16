"""Immigrants - 外来移民生成器。

完全随机生成新Genome，防止局部最优和生态同质化。"""
from typing import List
from trainer.ecology.evolution.population.initialize import PopulationInitializer
from core.logger import Logger

logger = Logger.get_logger("immigrants", "trainhub")


class ImmigrantGenerator:
    """外来移民生成器"""

    @classmethod
    def generate(cls, n: int) -> List:
        """生成n个随机移民"""
        immigrants = [PopulationInitializer._create_random_genome() for _ in range(n)]
        logger.debug(f"Generated {n} random immigrants")
        return immigrants
