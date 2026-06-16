"""Orthogonal Crossover - 正交交叉。

块级切片互换，而非逐基因均匀打乱。
语义上保持「块级」正交：因子段、CS段、组合段、生态段分别交叉。"""
import random
from typing import List, Tuple
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.genome.validator import GenomeValidator
from core.logger import Logger

logger = Logger.get_logger("crossover_orthogonal", "trainhub")


class OrthogonalCrossover:
    """正交交叉 - 块级切片互换"""

    @classmethod
    def crossover(cls, parent_a: Genome, parent_b: Genome) -> Tuple[Genome, Genome]:
        """对两个父代执行正交交叉，返回两个子代"""
        child_a = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_a))
        child_b = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_b))

        # 块级交叉：4个基因组各自独立决定是否交换
        blocks = [
            ("factor_genome", "factors"),
            ("cs_genome", None),
            ("portfolio_genome", None),
            ("ecology_genome", None),
        ]

        for block_name, _ in blocks:
            if random.random() < 0.5:
                # 交换这个块
                a_block = getattr(child_a, block_name)
                b_block = getattr(child_b, block_name)
                setattr(child_a, block_name, b_block)
                setattr(child_b, block_name, a_block)

        # 更新血统
        child_a.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        child_b.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        child_a.generation = max(parent_a.generation, parent_b.generation) + 1
        child_b.generation = max(parent_a.generation, parent_b.generation) + 1

        # 重置fitness (子代必须重新评估)
        child_a.fitness_score = 0.0
        child_a.fitness_details = {}
        child_b.fitness_score = 0.0
        child_b.fitness_details = {}

        # Clamp
        GenomeValidator.clamp(child_a)
        GenomeValidator.clamp(child_b)

        return child_a, child_b
