"""Discrete Mutation - 离散突变。

对离散参数（如rank_method, combine_method）进行随机替换。"""
import random
from trainer.ecology.evolution.genome.schema import Genome, CSGenome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer


class DiscreteMutator:
    """离散突变器 - 专门处理枚举型参数"""

    @classmethod
    def mutate(cls, genome: Genome, mutation_rate: float = 0.15) -> Genome:
        result = GenomeSerializer.from_dict(GenomeSerializer.to_dict(genome))

        # CS genome discrete params
        if random.random() < mutation_rate:
            result.cs_genome.rank_method = random.choice(CSGenome.RANK_METHODS)
        if random.random() < mutation_rate:
            result.cs_genome.combine_method = random.choice(CSGenome.COMBINE_METHODS)
        if random.random() < mutation_rate:
            result.cs_genome.neutralization = random.choice(CSGenome.NEUTRALIZATION_METHODS)

        # Factor enabled/disabled flips
        for name, gene in result.factor_genome.factors.items():
            if random.random() < mutation_rate * 0.3:
                gene.enabled = not gene.enabled

        # 重置fitness
        result.fitness_score = 0.0
        result.fitness_details = {}

        return result
