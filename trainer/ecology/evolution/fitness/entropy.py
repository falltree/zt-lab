"""Entropy Fitness - 基于熵的奖励。"""
from typing import Dict


class EntropyFitness:
    @classmethod
    def compute(cls, genome, ecology_reports: Dict = None) -> float:
        """计算熵奖励"""
        if ecology_reports is None:
            return 0.0
        entropy = ecology_reports.get("style_entropy", 0.5)
        target = genome.ecology_genome.entropy_target
        # 越接近目标熵值奖励越高
        deviation = abs(entropy - target)
        return max(0.0, 1.0 - deviation * 2.0)
