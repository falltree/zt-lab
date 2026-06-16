"""Crowding Fitness - 基于拥挤度的惩罚。"""
from typing import Dict


class CrowdingFitness:
    @classmethod
    def compute(cls, genome, ecology_reports: Dict = None) -> float:
        """计算拥挤惩罚"""
        if ecology_reports is None:
            return 0.0
        crowding_score = ecology_reports.get("crowding_score", 0.0)
        # 拥挤度越高惩罚越大
        return min(1.0, crowding_score * genome.ecology_genome.crowding_penalty)
