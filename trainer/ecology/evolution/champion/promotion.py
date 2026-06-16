"""Champion Promotion - 冠军晋升。

Challenger → Champion (需要用户确认Promote)
旧Champion → Retired
"""
from trainer.ecology.evolution.champion.archive import ChampionArchive
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("champion_promotion", "trainhub")


class ChampionPromotion:
    """冠军晋升管理器"""

    @classmethod
    def promote(cls, challenger_id: str) -> bool:
        """晋升挑战者为冠军。

        1. 加载挑战者
        2. 将当前冠军移到retired
        3. 挑战者成为新冠军
        """
        # Load challenger
        challengers = ChampionArchive.load_challengers()
        challenger = next((c for c in challengers if c.genome_id == challenger_id), None)
        if challenger is None:
            logger.error(f"Challenger not found: {challenger_id}")
            return False

        # Retire current champion
        current_champion = ChampionArchive.load_champion()
        if current_champion:
            cls._retire(current_champion)

        # Promote
        ChampionArchive.save_champion(challenger)
        logger.info(f"Champion promoted: {challenger_id}")
        return True

    @classmethod
    def _retire(cls, genome) -> None:
        """将冠军移到retired"""
        retired_dir = PathGuard.get_project_root() / "storage" / "evolution" / "retired"
        PathGuard.ensure_dir(retired_dir)
        path = retired_dir / f"{genome.genome_id}.json"
        GenomeSerializer.save(genome, path)
        logger.info(f"Champion retired: {genome.genome_id}")
