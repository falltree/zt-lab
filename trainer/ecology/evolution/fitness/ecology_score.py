"""Ecology Score - 生态贡献评分。"""
from typing import Dict


class EcologyScore:
    @classmethod
    def compute(cls, genome, ecology_reports: Dict = None) -> float:
        """计算生态贡献评分"""
        if ecology_reports is None:
            return 0.0

        # 综合生态指标
        diversity = ecology_reports.get("diversity_score", 0.5)
        synergy = ecology_reports.get("synergy_score", 0.5)
        allocation_quality = ecology_reports.get("allocation_score", 0.5)

        # 加权
        score = (diversity * 0.4 + synergy * 0.3 + allocation_quality * 0.3)
        return min(1.0, score * genome.ecology_genome.diversification_weight)
