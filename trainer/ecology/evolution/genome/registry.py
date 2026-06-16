"""Genome Registry - 基因组注册中心。

记录所有Genome的元信息、血统、状态。
存储位置: storage/evolution/genomes/
"""
from typing import Dict, List, Optional
from datetime import datetime

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer

logger = Logger.get_logger("genome_registry", "trainhub")


class GenomeRegistry:
    """基因组注册中心 - 追踪所有Genome的生命周期"""

    _EVOLUTION_DIR = "storage/evolution"
    _GENOMES_DIR = f"{_EVOLUTION_DIR}/genomes"

    @classmethod
    def _get_genomes_dir(cls) -> "pathlib.Path":
        return PathGuard.get_project_root() / cls._GENOMES_DIR

    @classmethod
    def register(cls, genome: Genome) -> None:
        """注册一个Genome（保存到磁盘）"""
        genomes_dir = cls._get_genomes_dir()
        PathGuard.ensure_dir(genomes_dir)
        path = genomes_dir / f"{genome.genome_id}.json"
        GenomeSerializer.save(genome, path)

    @classmethod
    def load(cls, genome_id: str) -> Optional[Genome]:
        """加载指定Genome"""
        path = cls._get_genomes_dir() / f"{genome_id}.json"
        if PathGuard.exists(path):
            return GenomeSerializer.load(path)
        return None

    @classmethod
    def list_genomes(cls) -> List[str]:
        """列出所有已注册的Genome ID"""
        genomes_dir = cls._get_genomes_dir()
        if not genomes_dir.exists():
            return []
        return sorted([f.stem for f in genomes_dir.glob("*.json")])

    @classmethod
    def get_lineage(cls, genome_id: str) -> List[str]:
        """获取Genome的血统链"""
        chain = []
        current_id = genome_id
        visited = set()
        while current_id and current_id not in visited:
            visited.add(current_id)
            chain.append(current_id)
            genome = cls.load(current_id)
            if genome and genome.parent_ids:
                current_id = genome.parent_ids[0]  # 追踪第一个父代
            else:
                break
        return chain

    @classmethod
    def get_children(cls, genome_id: str) -> List[str]:
        """获取Genome的所有子代"""
        children = []
        for gid in cls.list_genomes():
            genome = cls.load(gid)
            if genome and genome_id in genome.parent_ids:
                children.append(gid)
        return children

    @classmethod
    def get_best_genomes(cls, top_k: int = 10) -> List[Genome]:
        """获取fitness最高的Genome"""
        genomes = []
        for gid in cls.list_genomes():
            genome = cls.load(gid)
            if genome:
                genomes.append(genome)
        genomes.sort(key=lambda g: g.fitness_score, reverse=True)
        return genomes[:top_k]
