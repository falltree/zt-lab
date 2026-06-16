"""Archive Loader - 从冠军/挑战者档案加载精英Genome。"""
from typing import List, Optional
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.champion.archive import ChampionArchive
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("archive_loader", "trainhub")


class ArchiveLoader:
    """从档案加载精英Genome"""

    @classmethod
    def load_elites(cls, max_count: int = 5) -> List[Genome]:
        """加载精英Genome (champion + challengers)"""
        elites = []

        # Load champion
        champion = ChampionArchive.load_champion()
        if champion:
            elites.append(champion)

        # Load challengers
        challengers = ChampionArchive.load_challengers()
        elites.extend(challengers[:max_count - len(elites)])

        logger.info(f"Loaded {len(elites)} elite genomes from archive")
        return elites
