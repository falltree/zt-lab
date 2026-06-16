"""Adaptive Mutation - 自适应突变。

根据当前进化状态自动调整突变策略。
三阶段突变策略:
- Early phase (前30%代数): 高探索率，大尺度突变
- Middle phase (30%-70%): 平衡探索与利用
- Late phase (后30%): 低突变率，精细调优
- Stagnation: 重新提升突变率打破局部最优
"""
import random
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.mutation.gaussian import GaussianMutator
from trainer.ecology.evolution.mutation.discrete import DiscreteMutator
from core.logger import Logger

logger = Logger.get_logger("mutation_adaptive", "trainhub")


class AdaptiveMutator:
    """自适应突变器 - 三阶段 + stagnation感知"""

    # 基础参数
    BASE_RATE = 0.15
    BASE_SCALE = 1.0

    # 阶段参数
    EARLY_RATE = 0.25
    EARLY_SCALE = 1.5
    MIDDLE_RATE = 0.15
    MIDDLE_SCALE = 1.0
    LATE_RATE = 0.08
    LATE_SCALE = 0.6

    # Stagnation参数
    STAGNATION_RAMP = 1.25
    MAX_RATE = 0.55
    MAX_SCALE = 2.0

    @classmethod
    def mutate(cls, genome: Genome, mutation_rate: float = 0.15,
               stagnation_generations: int = 0,
               current_generation: int = 0,
               total_generations: int = 1) -> Genome:
        """自适应突变。

        Args:
            genome: 输入Genome
            mutation_rate: 基础突变率 (默认0.15)
            stagnation_generations: 连续无改进的代数
            current_generation: 当前代数 (0-based)
            total_generations: 总代数
        """
        # 1. 确定阶段
        phase = cls._get_phase(current_generation, total_generations)

        # 2. 根据阶段设定基础参数
        if phase == "early":
            base_rate = cls.EARLY_RATE
            base_scale = cls.EARLY_SCALE
        elif phase == "middle":
            base_rate = cls.MIDDLE_RATE
            base_scale = cls.MIDDLE_SCALE
        else:
            base_rate = cls.LATE_RATE
            base_scale = cls.LATE_SCALE

        # 3. Stagnation提升
        if stagnation_generations > 0:
            adjusted_rate = min(cls.MAX_RATE, base_rate * (cls.STAGNATION_RAMP ** stagnation_generations))
            adjusted_scale = min(cls.MAX_SCALE, base_scale * (cls.STAGNATION_RAMP ** stagnation_generations))
        else:
            adjusted_rate = base_rate
            adjusted_scale = base_scale

        if stagnation_generations > 3:
            logger.info(f"  Stagnation ({stagnation_generations} gens, phase={phase}), "
                       f"rate={adjusted_rate:.3f}, scale={adjusted_scale:.2f}")

        # 4. 高斯突变
        result = GaussianMutator.mutate(genome, mutation_rate=adjusted_rate, scale=adjusted_scale)

        # 5. 离散突变 (概率随阶段变化)
        discrete_prob = 0.4 if phase == "early" else 0.25 if phase == "middle" else 0.1
        if random.random() < discrete_prob:
            result = DiscreteMutator.mutate(result, mutation_rate=adjusted_rate * 0.5)

        return result

    @classmethod
    def _get_phase(cls, current: int, total: int) -> str:
        """确定当前进化阶段"""
        if total <= 0:
            total = 1
        progress = current / total
        if progress < 0.3:
            return "early"
        elif progress < 0.7:
            return "middle"
        else:
            return "late"
