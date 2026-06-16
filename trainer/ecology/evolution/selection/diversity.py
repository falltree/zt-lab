"""Diversity Selection - 多样性保持选择。

在选择时考虑个体间的多样性，避免种群过早收敛。"""
import random
from typing import List, Set
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("selection_diversity", "trainhub")


class DiversitySelection:
    """多样性保持选择器"""

    @classmethod
    def select(cls, population: List[Genome], n: int) -> List[Genome]:
        """选择n个多样性较好的个体"""
        if len(population) <= n:
            return list(population)

        # 计算每个genome的因子指纹
        def factor_fingerprint(g: Genome) -> Set[str]:
            return {name for name, gene in g.factor_genome.factors.items() if gene.enabled}

        selected = []
        # 先选fitness最高的
        sorted_pop = sorted(population, key=lambda g: g.fitness_score, reverse=True)
        selected.append(sorted_pop[0])

        # 然后选与已选个体最不同的
        while len(selected) < n:
            best_candidate = None
            best_diversity = -1

            for genome in population:
                if genome.genome_id in {g.genome_id for g in selected}:
                    continue

                # 计算与已选个体的平均Jaccard距离
                fp = factor_fingerprint(genome)
                if not fp:
                    continue

                diversity = 0
                for s in selected:
                    s_fp = factor_fingerprint(s)
                    if fp and s_fp:
                        union = len(fp | s_fp)
                        inter = len(fp & s_fp)
                        diversity += 1.0 - (inter / union if union > 0 else 0)

                avg_diversity = diversity / len(selected) if selected else 0
                # 加权：70%多样性 + 30% fitness
                max_fitness = max(g.fitness_score for g in population)
                fitness_norm = (genome.fitness_score / max_fitness) if max_fitness != 0 else 0
                score = 0.7 * avg_diversity + 0.3 * fitness_norm

                if score > best_diversity:
                    best_diversity = score
                    best_candidate = genome

            if best_candidate:
                selected.append(best_candidate)
            else:
                break

        return selected
