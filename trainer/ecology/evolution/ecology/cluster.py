"""Evolution Cluster - 进化感知的Alpha聚类。

接入现有AlphaClusterEngine，为Evolution提供聚类信息。"""
from typing import Dict, List
from core.logger import Logger

logger = Logger.get_logger("evolution_cluster", "trainhub")


class EvolutionCluster:
    """进化感知聚类器"""

    @classmethod
    def compute_cluster_diversity(cls, genome, population) -> float:
        """计算genome在种群中的聚类多样性"""
        # 简化实现：基于启用因子的Jaccard距离
        def factor_set(g):
            return {n for n, gene in g.factor_genome.factors.items() if gene.enabled}

        target = factor_set(genome)
        if not target:
            return 0.0

        diversities = []
        for other in population:
            if other.genome_id == genome.genome_id:
                continue
            other_set = factor_set(other)
            if not other_set:
                continue
            union = len(target | other_set)
            inter = len(target & other_set)
            diversities.append(1.0 - (inter / union if union > 0 else 0))

        return sum(diversities) / len(diversities) if diversities else 0.5
