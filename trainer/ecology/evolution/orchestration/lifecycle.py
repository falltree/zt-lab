"""Evolution Lifecycle - 演化生命周期管理。"""
from typing import Dict, Optional
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("evolution_lifecycle", "trainhub")


class EvolutionLifecycle:
    """演化生命周期管理器"""

    @classmethod
    def start_epoch(cls, config: Dict = None) -> str:
        """启动新的演化纪元"""
        from trainer.ecology.evolution.runtime.metadata import EvolutionMetadata
        meta = EvolutionMetadata()
        meta.save()
        logger.info(f"Epoch started: {meta.epoch_id}")
        return meta.epoch_id

    @classmethod
    def end_epoch(cls, epoch_id: str, results: Dict) -> None:
        """结束演化纪元"""
        logger.info(f"Epoch ended: {epoch_id}, best_fitness={results.get('best_fitness', 0):.4f}")

    @classmethod
    def get_status(cls) -> Dict:
        """获取当前演化状态"""
        from trainer.ecology.evolution.champion.archive import ChampionArchive
        champion = ChampionArchive.load_champion()
        return {
            "has_champion": champion is not None,
            "champion_id": champion.genome_id if champion else None,
            "champion_fitness": champion.fitness_score if champion else 0.0,
        }
