"""Champion Archive - 冠军/挑战者档案。

storage/evolution/champions/  - 当前冠军
storage/evolution/challengers/ - 挑战者
storage/evolution/retired/    - 退役冠军
"""
from typing import Optional, List
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("champion_archive", "trainhub")


class ChampionArchive:
    """冠军/挑战者档案管理"""

    @classmethod
    def _get_dir(cls, category: str):
        return PathGuard.get_project_root() / "storage" / "evolution" / category

    @classmethod
    def save_champion(cls, genome: Genome) -> None:
        """保存为冠军"""
        path = cls._get_dir("champions") / f"{genome.genome_id}.json"
        PathGuard.ensure_dir(path.parent)
        GenomeSerializer.save(genome, path)
        logger.info(f"Champion saved: {genome.genome_id}")

    @classmethod
    def save_challenger(cls, genome: Genome) -> None:
        """保存为挑战者"""
        path = cls._get_dir("challengers") / f"{genome.genome_id}.json"
        PathGuard.ensure_dir(path.parent)
        GenomeSerializer.save(genome, path)
        logger.info(f"Challenger saved: {genome.genome_id}")

    @classmethod
    def load_champion(cls) -> Optional[Genome]:
        """加载当前冠军 (fitness最高的)"""
        champions_dir = cls._get_dir("champions")
        if not champions_dir.exists():
            return None

        champions = []
        for f in champions_dir.glob("*.json"):
            genome = GenomeSerializer.load(f)
            champions.append(genome)

        if not champions:
            return None
        return max(champions, key=lambda g: g.fitness_score)

    @classmethod
    def load_challengers(cls) -> List[Genome]:
        """加载所有挑战者"""
        challengers_dir = cls._get_dir("challengers")
        if not challengers_dir.exists():
            return []

        challengers = []
        for f in challengers_dir.glob("*.json"):
            genome = GenomeSerializer.load(f)
            challengers.append(genome)

        return sorted(challengers, key=lambda g: g.fitness_score, reverse=True)
