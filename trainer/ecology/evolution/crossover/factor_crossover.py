"""Factor Crossover - 因子级交叉。

在因子基因组内部，逐因子交换权重和参数。"""
import random
from typing import Tuple
from trainer.ecology.evolution.genome.schema import Genome, FactorGene
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.genome.validator import GenomeValidator
from core.logger import Logger

logger = Logger.get_logger("crossover_factor", "trainhub")


class FactorCrossover:
    """因子级交叉"""

    @classmethod
    def crossover(cls, parent_a: Genome, parent_b: Genome) -> Tuple[Genome, Genome]:
        """逐因子交叉：权重和参数独立交换"""
        child_a = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_a))
        child_b = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_b))

        # 获取所有因子名称的并集
        all_factors = set(child_a.factor_genome.factors.keys()) | set(child_b.factor_genome.factors.keys())

        for name in all_factors:
            gene_a = child_a.factor_genome.factors.get(name)
            gene_b = child_b.factor_genome.factors.get(name)

            if gene_a is None or gene_b is None:
                continue

            # 50%概率交换权重
            if random.random() < 0.5:
                gene_a.weight, gene_b.weight = gene_b.weight, gene_a.weight

            # 50%概率交换enabled状态
            if random.random() < 0.5:
                gene_a.enabled, gene_b.enabled = gene_b.enabled, gene_a.enabled

            # 50%概率交换参数
            if random.random() < 0.5:
                gene_a.params, gene_b.params = dict(gene_b.params), dict(gene_a.params)

        child_a.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        child_b.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        GenomeValidator.clamp(child_a)
        GenomeValidator.clamp(child_b)
        return child_a, child_b
