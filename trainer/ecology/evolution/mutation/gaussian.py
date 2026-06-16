"""Gaussian Mutation - 高斯突变。

对Genome各层参数施加加性高斯扰动。"""
import random
import copy
from typing import Optional
from trainer.ecology.evolution.genome.schema import Genome, RegimeAwareGenome, DynamicWindowGenome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.genome.validator import GenomeValidator
from core.logger import Logger

logger = Logger.get_logger("mutation_gaussian", "trainhub")


class GaussianMutator:
    """高斯突变器"""

    # 各参数的默认标准差
    FACTOR_WEIGHT_STD = 0.3
    FACTOR_PARAM_STD = 2.0
    PORTFOLIO_INT_STD = 3.0
    PORTFOLIO_FLOAT_STD = 0.02
    ECOLOGY_STD = 0.2

    @classmethod
    def mutate(cls, genome: Genome, mutation_rate: float = 0.15, scale: float = 1.0) -> Genome:
        """对Genome施加高斯突变。

        Args:
            genome: 输入Genome
            mutation_rate: 每个基因的突变概率 (默认0.15)
            scale: 突变幅度缩放 (默认1.0, 1.5为加大尺度)

        Returns:
            突变后的Genome (新对象)
        """
        result = GenomeSerializer.from_dict(GenomeSerializer.to_dict(genome))

        # Mutate factor genome
        for name, gene in result.factor_genome.factors.items():
            if random.random() < mutation_rate:
                # Mutate weight
                gene.weight += random.gauss(0, cls.FACTOR_WEIGHT_STD * scale)
            if random.random() < mutation_rate:
                # Mutate params
                for param, value in gene.params.items():
                    if isinstance(value, int):
                        gene.params[param] = max(1, value + int(random.gauss(0, cls.FACTOR_PARAM_STD * scale)))
                    elif isinstance(value, float):
                        gene.params[param] = value + random.gauss(0, cls.FACTOR_PARAM_STD * scale * 0.1)
            if random.random() < mutation_rate * 0.3:
                # Flip enabled (lower probability)
                gene.enabled = not gene.enabled

        # Mutate CS genome
        if random.random() < mutation_rate:
            from trainer.ecology.evolution.genome.schema import CSGenome
            result.cs_genome.rank_method = random.choice(CSGenome.RANK_METHODS)
        if random.random() < mutation_rate:
            from trainer.ecology.evolution.genome.schema import CSGenome
            result.cs_genome.combine_method = random.choice(CSGenome.COMBINE_METHODS)
        if random.random() < mutation_rate:
            from trainer.ecology.evolution.genome.schema import CSGenome
            result.cs_genome.neutralization = random.choice(CSGenome.NEUTRALIZATION_METHODS)

        # Mutate portfolio genome
        p = result.portfolio_genome
        if random.random() < mutation_rate:
            p.topk = max(10, p.topk + int(random.gauss(0, cls.PORTFOLIO_INT_STD * scale)))
        if random.random() < mutation_rate:
            p.rebalance_days = max(1, p.rebalance_days + int(random.gauss(0, 2.0 * scale)))
        if random.random() < mutation_rate:
            p.max_position += random.gauss(0, cls.PORTFOLIO_FLOAT_STD * scale)
        if random.random() < mutation_rate:
            p.sector_cap += random.gauss(0, 0.05 * scale)

        # Mutate ecology genome
        e = result.ecology_genome
        if random.random() < mutation_rate:
            e.crowding_penalty += random.gauss(0, cls.ECOLOGY_STD * scale)
        if random.random() < mutation_rate:
            e.entropy_target += random.gauss(0, cls.ECOLOGY_STD * scale * 0.5)
        if random.random() < mutation_rate:
            e.diversification_weight += random.gauss(0, cls.ECOLOGY_STD * scale)
        if random.random() < mutation_rate:
            e.allocation_temperature += random.gauss(0, cls.ECOLOGY_STD * scale)

        # Mutate regime aware genome
        ra = result.regime_aware_genome
        if ra.enabled:
            if random.random() < mutation_rate:
                for regime in RegimeAwareGenome.REGIME_TYPES:
                    if regime not in ra.regime_weights:
                        ra.regime_weights[regime] = {}
                    for factor_name in result.factor_genome.factors:
                        if result.factor_genome.factors[factor_name].enabled:
                            if factor_name not in ra.regime_weights[regime]:
                                ra.regime_weights[regime][factor_name] = result.factor_genome.factors[factor_name].weight
                            if random.random() < mutation_rate:
                                ra.regime_weights[regime][factor_name] += random.gauss(0, cls.FACTOR_WEIGHT_STD * scale)
        if random.random() < mutation_rate * 0.3:
            ra.enabled = not ra.enabled

        # Mutate dynamic window genome
        dw = result.dynamic_window_genome
        if dw.enabled:
            if random.random() < mutation_rate:
                for regime in DynamicWindowGenome.REGIME_TYPES:
                    if regime not in dw.regime_params:
                        dw.regime_params[regime] = {}
                    for factor_name, gene in result.factor_genome.factors.items():
                        if gene.enabled and factor_name in GenomeValidator.FACTOR_PARAM_BOUNDS:
                            if factor_name not in dw.regime_params[regime]:
                                dw.regime_params[regime][factor_name] = dict(gene.params)
                            for param, value in dw.regime_params[regime][factor_name].items():
                                if random.random() < mutation_rate:
                                    if isinstance(value, int):
                                        dw.regime_params[regime][factor_name][param] = max(1, value + int(random.gauss(0, cls.FACTOR_PARAM_STD * scale)))
                                    elif isinstance(value, float):
                                        dw.regime_params[regime][factor_name][param] = value + random.gauss(0, cls.FACTOR_PARAM_STD * scale * 0.1)
        if random.random() < mutation_rate * 0.3:
            dw.enabled = not dw.enabled

        # Mutate portfolio genome new fields
        if random.random() < mutation_rate * 0.3:
            from trainer.ecology.evolution.genome.schema import PortfolioGenome
            result.portfolio_genome.rebalance_mode = random.choice(PortfolioGenome.REBALANCE_MODES)
        if random.random() < mutation_rate * 0.3:
            from trainer.ecology.evolution.genome.schema import PortfolioGenome
            result.portfolio_genome.concentration_mode = random.choice(PortfolioGenome.CONCENTRATION_MODES)

        # Clamp to valid bounds
        GenomeValidator.clamp(result)

        # 重置fitness (突变后的个体必须重新评估)
        result.fitness_score = 0.0
        result.fitness_details = {}

        return result
