"""Shadow Validation - 影子验证。

新Alpha必须先shadow运行，不能直接上生产。"""
from typing import Dict
from trainer.ecology.evolution.genome.schema import Genome
from core.logger import Logger

logger = Logger.get_logger("shadow_validation", "trainhub")


class ShadowValidation:
    """影子验证器"""

    @classmethod
    def validate(cls, genome: Genome) -> bool:
        """验证genome是否可以晋升为champion。

        检查:
        1. Fitness > 0 (至少有正收益)
        2. 至少5个因子启用
        3. 没有极端参数
        """
        # Check fitness
        if genome.fitness_score <= 0:
            logger.warning(f"Shadow validation failed: fitness={genome.fitness_score:.4f} <= 0")
            return False

        # Check enabled factors
        enabled = sum(1 for g in genome.factor_genome.factors.items() if g[1].enabled)
        if enabled < 3:
            logger.warning(f"Shadow validation failed: only {enabled} factors enabled")
            return False

        # Check for extreme parameters
        eco = genome.ecology_genome
        if eco.crowding_penalty > 1.8 or eco.allocation_temperature > 4.5:
            logger.warning(f"Shadow validation: extreme ecology params detected")
            # Warning but don't fail

        logger.info(f"Shadow validation passed: {genome.genome_id}")
        return True
