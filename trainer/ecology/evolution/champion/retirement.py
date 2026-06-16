"""Champion Retirement - 冠军退役。"""
from trainer.ecology.evolution.champion.archive import ChampionArchive
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("champion_retirement", "trainhub")


class ChampionRetirement:
    """冠军退役管理器"""

    @classmethod
    def retire(cls, genome_id: str) -> bool:
        """退役指定冠军"""
        champion = ChampionArchive.load_champion()
        if champion and champion.genome_id == genome_id:
            retired_dir = PathGuard.get_project_root() / "storage" / "evolution" / "retired"
            PathGuard.ensure_dir(retired_dir)
            GenomeSerializer.save(champion, retired_dir / f"{genome_id}.json")
            logger.info(f"Champion retired: {genome_id}")
            return True
        return False
