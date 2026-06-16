"""Diversity Penalty - 基因组距离惩罚。

计算两个Genome之间的结构距离，距离过近则降低fitness。
解决Population Collapse问题。
"""
import numpy as np
from typing import Dict, List
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("diversity_penalty", "trainhub")


class GenomeDistance:
    """基因组距离计算器"""

    @classmethod
    def compute(cls, genome_a: Genome, genome_b: Genome) -> float:
        """计算两个Genome之间的归一化距离 [0, 1]。

        距离由4个维度组成:
        1. Factor enabled pattern (Jaccard距离)
        2. Factor weight distance (余弦距离)
        3. Portfolio structure distance
        4. Regime-aware structure distance
        """
        d_enabled = cls._enabled_distance(genome_a, genome_b)
        d_weight = cls._weight_distance(genome_a, genome_b)
        d_portfolio = cls._portfolio_distance(genome_a, genome_b)
        d_regime = cls._regime_aware_distance(genome_a, genome_b)

        distance = 0.30 * d_enabled + 0.35 * d_weight + 0.20 * d_portfolio + 0.15 * d_regime
        return distance

    @classmethod
    def _enabled_distance(cls, a: Genome, b: Genome) -> float:
        """因子启用模式的Jaccard距离"""
        set_a = {n for n, g in a.factor_genome.factors.items() if g.enabled}
        set_b = {n for n, g in b.factor_genome.factors.items() if g.enabled}
        if not set_a and not set_b:
            return 0.0
        intersection = set_a & set_b
        union = set_a | set_b
        return 1.0 - len(intersection) / len(union)

    @classmethod
    def _weight_distance(cls, a: Genome, b: Genome) -> float:
        """因子权重的余弦距离"""
        all_factors = set(a.factor_genome.factors.keys()) | set(b.factor_genome.factors.keys())
        if not all_factors:
            return 0.0
        vec_a = []
        vec_b = []
        for f in all_factors:
            ga = a.factor_genome.factors.get(f)
            gb = b.factor_genome.factors.get(f)
            wa = ga.weight if ga and ga.enabled else 0.0
            wb = gb.weight if gb and gb.enabled else 0.0
            vec_a.append(wa)
            vec_b.append(wb)
        arr_a = np.array(vec_a)
        arr_b = np.array(vec_b)
        norm_a = np.linalg.norm(arr_a)
        norm_b = np.linalg.norm(arr_b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 1.0
        cosine_sim = np.dot(arr_a, arr_b) / (norm_a * norm_b)
        return 1.0 - max(-1.0, min(1.0, cosine_sim)) / 2.0

    @classmethod
    def _portfolio_distance(cls, a: Genome, b: Genome) -> float:
        """组合结构距离"""
        pa = a.portfolio_genome
        pb = b.portfolio_genome
        d_topk = abs(pa.topk - pb.topk) / 90.0
        d_reb = abs(pa.rebalance_days - pb.rebalance_days) / 19.0
        d_conc = 0.0 if pa.concentration_mode == pb.concentration_mode else 1.0
        d_mode = 0.0 if pa.rebalance_mode == pb.rebalance_mode else 1.0
        return (d_topk + d_reb + d_conc + d_mode) / 4.0

    @classmethod
    def _regime_aware_distance(cls, a: Genome, b: Genome) -> float:
        """Regime-aware结构距离"""
        ra = a.regime_aware_genome
        rb = b.regime_aware_genome
        if ra.enabled != rb.enabled:
            return 1.0
        if not ra.enabled and not rb.enabled:
            return 0.0
        regimes_a = set(ra.regime_weights.keys())
        regimes_b = set(rb.regime_weights.keys())
        if not regimes_a and not regimes_b:
            return 0.0
        intersection = regimes_a & regimes_b
        union = regimes_a | regimes_b
        return 1.0 - len(intersection) / len(union)


class DiversityPenalty:
    """多样性惩罚 - 防止Population Collapse"""

    SIMILARITY_THRESHOLD = 0.15
    MAX_PENALTY = 0.30

    @classmethod
    def compute(cls, genome: Genome, population: List[Genome]) -> float:
        """计算genome相对于种群的最小距离惩罚。

        如果genome与种群中任何个体过于相似，则施加惩罚。
        返回 [0, MAX_PENALTY] 范围的惩罚值。
        """
        if len(population) <= 1:
            return 0.0

        min_distance = 1.0
        for other in population:
            if other.genome_id == genome.genome_id:
                continue
            d = GenomeDistance.compute(genome, other)
            min_distance = min(min_distance, d)

        if min_distance < cls.SIMILARITY_THRESHOLD:
            penalty = cls.MAX_PENALTY * (1.0 - min_distance / cls.SIMILARITY_THRESHOLD)
            return penalty
        return 0.0

    @classmethod
    def compute_population_diversity(cls, population: List[Genome]) -> float:
        """计算种群整体多样性 (平均两两距离)"""
        if len(population) <= 1:
            return 1.0
        distances = []
        for i in range(len(population)):
            for j in range(i + 1, len(population)):
                d = GenomeDistance.compute(population[i], population[j])
                distances.append(d)
        return float(np.mean(distances)) if distances else 0.0
