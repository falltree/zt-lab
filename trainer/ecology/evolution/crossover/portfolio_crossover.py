"""Portfolio Crossover - 组合级交叉。"""
import random
from typing import Tuple
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.genome.validator import GenomeValidator


class PortfolioCrossover:
    """组合级交叉 - 逐参数交换"""

    @classmethod
    def crossover(cls, parent_a: Genome, parent_b: Genome) -> Tuple[Genome, Genome]:
        child_a = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_a))
        child_b = GenomeSerializer.from_dict(GenomeSerializer.to_dict(parent_b))

        pa, pb = child_a.portfolio_genome, child_b.portfolio_genome
        for attr in ["topk", "rebalance_days", "max_position", "sector_cap", "min_liquidity", "max_drawdown_stop"]:
            if random.random() < 0.5:
                va, vb = getattr(pa, attr), getattr(pb, attr)
                setattr(pa, attr, vb)
                setattr(pb, attr, va)

        child_a.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        child_b.parent_ids = [parent_a.genome_id, parent_b.genome_id]
        GenomeValidator.clamp(child_a)
        GenomeValidator.clamp(child_b)
        return child_a, child_b
