"""Population Initialization - 种群初始化。

1-4-5黄金法则:
- 10% Elite Seeds (旧神火种)
- 40% Mutated Seeds (伴生变异群)
- 50% Random Immigrants (外来移民)
"""
import random
from typing import List, Optional
from trainer.ecology.evolution.genome.schema import Genome, FactorGenome, FactorGene, CSGenome, PortfolioGenome, EcologyGenome, RegimeAwareGenome, DynamicWindowGenome
from trainer.ecology.evolution.genome.validator import GenomeValidator
from core.logger import Logger

logger = Logger.get_logger("population_init", "trainhub")

# Supported factors with default params
DEFAULT_FACTOR_PARAMS = {
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "rsi": {"window": 14},
    "kdj": {"n": 9, "m1": 3, "m2": 3},
    "dmi": {"n": 14, "m": 6},
    "cci": {"n": 14},
    "adtm": {"n": 23},
    "boll": {"window": 20, "num_std": 2.0},
    "vol": {"window": 5},
    "dxqr": {"n": 10},
    "zlcc": {"window": 12},
}


class PopulationInitializer:
    """种群初始化器 - 1-4-5黄金法则"""

    @classmethod
    def initialize(cls, pop_size: int = 24, elites: List[Genome] = None) -> List[Genome]:
        """初始化种群。

        Args:
            pop_size: 种群大小 (推荐16/24/32/64)
            elites: 精英种子列表 (来自champion/challenger)

        Returns:
            初始种群
        """
        n_elite = max(1, int(pop_size * 0.10))   # 10%
        n_mutated = max(1, int(pop_size * 0.40))   # 40%
        n_random = pop_size - n_elite - n_mutated   # 50%

        population = []

        # 1. Elite Seeds (10%)
        elite_seeds = cls._select_elites(elites or [], n_elite)
        population.extend(elite_seeds)
        logger.info(f"  Elite seeds: {len(elite_seeds)}/{pop_size}")

        # 2. Mutated Seeds (40%)
        mutated_seeds = cls._generate_mutated_seeds(elite_seeds, n_mutated)
        population.extend(mutated_seeds)
        logger.info(f"  Mutated seeds: {len(mutated_seeds)}/{pop_size}")

        # 3. Random Immigrants (50%)
        random_immigrants = cls._generate_random_immigrants(n_random)
        population.extend(random_immigrants)
        logger.info(f"  Random immigrants: {len(random_immigrants)}/{pop_size}")

        # Validate and clamp all genomes
        for genome in population:
            GenomeValidator.clamp(genome)

        return population

    @classmethod
    def _select_elites(cls, candidates: List[Genome], n: int) -> List[Genome]:
        """选择精英种子"""
        if not candidates:
            # 无历史精英，生成默认Genome作为种子
            return [cls._create_default_genome() for _ in range(n)]

        # 按fitness排序，取前n个
        sorted_candidates = sorted(candidates, key=lambda g: g.fitness_score, reverse=True)
        selected = []
        for i in range(min(n, len(sorted_candidates))):
            # 深拷贝
            from trainer.ecology.evolution.genome.serializer import GenomeSerializer
            genome = GenomeSerializer.from_dict(GenomeSerializer.to_dict(sorted_candidates[i]))
            genome.generation = 0
            genome.parent_ids = [sorted_candidates[i].genome_id]
            selected.append(genome)

        # 不足时用默认Genome补齐
        while len(selected) < n:
            selected.append(cls._create_default_genome())

        return selected

    @classmethod
    def _generate_mutated_seeds(cls, elites: List[Genome], n: int) -> List[Genome]:
        """生成变异种子 - 基于精英加大尺度高斯扰动"""
        from trainer.ecology.evolution.mutation.gaussian import GaussianMutator

        seeds = []
        for i in range(n):
            parent = random.choice(elites) if elites else cls._create_default_genome()
            # 1.5倍突变幅度
            mutated = GaussianMutator.mutate(parent, mutation_rate=0.5, scale=1.5)
            mutated.parent_ids = [parent.genome_id]
            seeds.append(mutated)
        return seeds

    @classmethod
    def _generate_random_immigrants(cls, n: int) -> List[Genome]:
        """生成随机移民 - 完全随机，打破局部最优"""
        immigrants = []
        for i in range(n):
            genome = cls._create_random_genome()
            immigrants.append(genome)
        return immigrants

    @classmethod
    def _create_default_genome(cls) -> Genome:
        """创建默认Genome（基于当前生产配置）"""
        factors = {}
        for name, params in DEFAULT_FACTOR_PARAMS.items():
            factors[name] = FactorGene(
                name=name,
                enabled=True,
                weight=round(random.uniform(0.5, 1.5), 2),
                params=dict(params),
            )

        return Genome(
            factor_genome=FactorGenome(factors=factors),
            cs_genome=CSGenome(),
            portfolio_genome=PortfolioGenome(),
            ecology_genome=EcologyGenome(),
        )

    @classmethod
    def _create_random_genome(cls) -> Genome:
        """创建完全随机Genome"""
        factors = {}
        for name, params in DEFAULT_FACTOR_PARAMS.items():
            # 随机启用/禁用 (60%概率启用)
            enabled = random.random() < 0.6
            factors[name] = FactorGene(
                name=name,
                enabled=enabled,
                weight=round(random.uniform(-1.5, 1.5), 2) if enabled else 0.0,
                params={k: round(random.uniform(max(0.5, v * 0.5), v * 1.5), 2) if isinstance(v, float) else random.randint(max(1, v - 5), v + 5) for k, v in params.items()},
            )

        # 确保至少3个因子启用
        enabled_count = sum(1 for f in factors.values() if f.enabled)
        if enabled_count < 3:
            disabled = [n for n, f in factors.items() if not f.enabled]
            for name in random.sample(disabled, min(3 - enabled_count, len(disabled))):
                factors[name].enabled = True
                factors[name].weight = round(random.uniform(0.5, 1.5), 2)

        # Regime-aware genome (30%概率启用)
        regime_aware = RegimeAwareGenome(enabled=random.random() < 0.3)
        if regime_aware.enabled:
            for regime in RegimeAwareGenome.REGIME_TYPES:
                regime_aware.regime_weights[regime] = {}
                for name, fg in factors.items():
                    if fg.enabled:
                        regime_aware.regime_weights[regime][name] = round(random.uniform(-1.5, 1.5), 2)

        # Dynamic window genome (20%概率启用)
        dynamic_window = DynamicWindowGenome(enabled=random.random() < 0.2)
        if dynamic_window.enabled:
            for regime in DynamicWindowGenome.REGIME_TYPES:
                dynamic_window.regime_params[regime] = {}
                for name, fg in factors.items():
                    if fg.enabled and name in DEFAULT_FACTOR_PARAMS:
                        dynamic_window.regime_params[regime][name] = {
                            k: round(random.uniform(max(0.5, v * 0.5), v * 1.5), 2) if isinstance(v, float) else random.randint(max(1, v - 5), v + 5)
                            for k, v in DEFAULT_FACTOR_PARAMS[name].items()
                        }

        rank_methods = CSGenome.RANK_METHODS
        combine_methods = CSGenome.COMBINE_METHODS
        neutralizations = CSGenome.NEUTRALIZATION_METHODS

        return Genome(
            factor_genome=FactorGenome(factors=factors),
            cs_genome=CSGenome(
                rank_method=random.choice(rank_methods),
                combine_method=random.choice(combine_methods),
                neutralization=random.choice(neutralizations),
            ),
            portfolio_genome=PortfolioGenome(
                topk=random.randint(20, 80),
                rebalance_days=random.randint(1, 10),
                max_position=round(random.uniform(0.01, 0.08), 3),
                sector_cap=round(random.uniform(0.10, 0.40), 2),
                rebalance_mode=random.choice(PortfolioGenome.REBALANCE_MODES),
                concentration_mode=random.choice(PortfolioGenome.CONCENTRATION_MODES),
            ),
            ecology_genome=EcologyGenome(
                crowding_penalty=round(random.uniform(0.1, 1.5), 2),
                entropy_target=round(random.uniform(0.2, 0.8), 2),
                diversification_weight=round(random.uniform(0.2, 1.5), 2),
                allocation_temperature=round(random.uniform(0.5, 3.0), 2),
            ),
            regime_aware_genome=regime_aware,
            dynamic_window_genome=dynamic_window,
        )
