"""Evolution Configs - 演化配置。"""
from datetime import datetime
from typing import Dict, Optional


class EvolutionConfigs:
    """演化配置"""

    def __init__(self, **kwargs):
        self.epoch_id: str = kwargs.get("epoch_id", f"e_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.population_size: int = kwargs.get("population_size", 24)
        self.n_generations: int = kwargs.get("n_generations", 30)
        self.mutation_rate: float = kwargs.get("mutation_rate", 0.15)
        self.crossover_rate: float = kwargs.get("crossover_rate", 0.5)
        self.elite_ratio: float = kwargs.get("elite_ratio", 0.05)
        self.tournament_size: int = kwargs.get("tournament_size", 3)
        self.stagnation_threshold: int = kwargs.get("stagnation_threshold", 5)

        # Hardware constraints
        self.max_population: int = 64
        self.max_generations: int = 50

    @classmethod
    def from_dict(cls, d: Dict) -> "EvolutionConfigs":
        return cls(**d)

    def to_dict(self) -> Dict:
        return {
            "epoch_id": self.epoch_id,
            "population_size": self.population_size,
            "n_generations": self.n_generations,
            "mutation_rate": self.mutation_rate,
            "crossover_rate": self.crossover_rate,
            "elite_ratio": self.elite_ratio,
            "tournament_size": self.tournament_size,
        }
