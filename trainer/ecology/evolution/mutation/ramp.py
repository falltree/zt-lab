"""Mutation Ramp - 突变斜坡。

连续多代无显著改进时，上调突变概率与突变幅度。"""
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.mutation.gaussian import GaussianMutator
from core.logger import Logger

logger = Logger.get_logger("mutation_ramp", "trainhub")


class MutationRamp:
    """突变斜坡 - 逐步提升突变强度"""

    BASE_RATE = 0.15
    MAX_RATE = 0.55
    BASE_SCALE = 1.0
    MAX_SCALE = 2.0
    RAMP_FACTOR = 1.25  # 每代放大因子

    @classmethod
    def compute_params(cls, stagnation_generations: int):
        """计算当前突变参数"""
        rate = min(cls.MAX_RATE, cls.BASE_RATE * (cls.RAMP_FACTOR ** stagnation_generations))
        scale = min(cls.MAX_SCALE, cls.BASE_SCALE * (cls.RAMP_FACTOR ** stagnation_generations))
        return rate, scale

    @classmethod
    def mutate(cls, genome: Genome, stagnation_generations: int = 0):
        """带斜坡的突变"""
        rate, scale = cls.compute_params(stagnation_generations)
        return GaussianMutator.mutate(genome, mutation_rate=rate, scale=scale)
