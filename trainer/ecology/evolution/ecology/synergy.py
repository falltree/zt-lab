"""Alpha Synergy - Alpha协同效应检测。"""
from typing import List, Dict
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("evolution_synergy", "trainhub")


class SynergyDetector:
    """Alpha协同效应检测器"""

    @classmethod
    def detect_synergy(cls, genome: Genome, population: List[Genome]) -> float:
        """检测genome与种群的协同效应。

        协同效应: 互补的因子组合 > 相同因子组合
        """
        def factor_set(g):
            return {n for n, gene in g.factor_genome.factors.items() if gene.enabled}

        target = factor_set(genome)
        if not target:
            return 0.0

        # 计算与种群的互补度
        complement_scores = []
        for other in population:
            if other.genome_id == genome.genome_id:
                continue
            other_set = factor_set(other)
            if not other_set:
                continue

            # 互补 = 对方有我没有的因子
            complement = len(other_set - target)
            total = len(target | other_set)
            complement_scores.append(complement / total if total > 0 else 0)

        return sum(complement_scores) / len(complement_scores) if complement_scores else 0.5
