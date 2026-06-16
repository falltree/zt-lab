"""Ecology Crossover - 生态级交叉。"""
import random
from typing import Tuple
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.genome.validator import GenomeValidator


class EcologyCrossover:
    """生态级交叉 - 逐参数交换"""

    @classmethod
    def crossover(cls, parent_a: Genome, parent_b: Genome) -> Tuple[Genome, Genome]:
        child_a = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_a))
        child_b = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_b))

        ea, eb = child_a.ecology_genome, child_b.ecology_genome
        for attr in ["crowding_penalty", "entropy_target", "diversification_weight", "allocation_temperature"]:
            if random.random() < 0.5:
                va, vb = getattr(ea, attr), getattr(eb, attr)
                setattr(ea, attr, vb)
                setattr(eb, attr, va)

        child_a.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        child_b.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        GenomeValidator.clamp(child_a)
        GenomeValidator.clamp(child_b)
        return child_a, child_b
