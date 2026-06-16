import gc
import json
import numpy as np
import polars as pl
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
from datetime import datetime
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.ecology.species_formation import Species
from trainer.ecology.niche_discovery import SpeciesNicheProfile, NicheDiscovery

logger = Logger.get_logger("meta_evolution", "trainhub")

@dataclass
class MetaGenome:
    genome_id: str
    regime_weights: Dict[str, Dict[str, float]] = field(default_factory=dict)
    fitness: float = 0.0
    fitness_details: Dict[str, float] = field(default_factory=dict)
    generation: int = 0
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not self.genome_id:
            self.genome_id = f"meta_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MetaGenome":
        return cls(**d)


REGIME_TYPES = ["bull", "bear", "sideways", "volatile"]


class MetaEvolution:

    POP_SIZE = 20
    N_GENERATIONS = 15
    MUTATION_STD = 0.10
    ELITE_RATIO = 0.20

    def evolve(
        self,
        species_list: List[Species],
        niche_profiles: Dict[str, SpeciesNicheProfile],
        snapshot_history: pl.DataFrame = None,
        n_generations: int = None,
        pop_size: int = None,
    ) -> MetaGenome:
        n_gen = n_generations or self.N_GENERATIONS
        n_pop = pop_size or self.POP_SIZE

        if not species_list:
            logger.warning("No species for meta evolution")
            return MetaGenome()

        logger.info(f"Meta Evolution: {n_pop} pop, {n_gen} gen, {len(species_list)} species")

        species_ids = [s.species_id for s in species_list]
        founder = self._create_founder(species_ids)

        population = [self._mutate(founder, self.MUTATION_STD * 2) for _ in range(n_pop - 1)]
        population.insert(0, founder)

        best_genome = founder

        for gen in range(n_gen):
            for genome in population:
                fitness = self._evaluate_fitness(genome, niche_profiles, snapshot_history)
                genome.fitness = fitness

            population.sort(key=lambda g: g.fitness, reverse=True)

            if population[0].fitness > best_genome.fitness:
                best_genome = population[0]

            n_elite = max(1, int(n_pop * self.ELITE_RATIO))
            elites = population[:n_elite]

            new_pop = list(elites)
            while len(new_pop) < n_pop:
                parent = elites[np.random.randint(len(elites))]
                child = self._mutate(parent, self.MUTATION_STD)
                new_pop.append(child)

            population = new_pop

            if (gen + 1) % 5 == 0:
                logger.info(f"  Gen {gen + 1}/{n_gen}: best_fitness={best_genome.fitness:.4f}")

        best_genome.generation = n_gen
        logger.info(f"  Best fitness: {best_genome.fitness:.4f}")

        self._save_meta_genome(best_genome)

        return best_genome

    def _create_founder(self, species_ids: List[str]) -> MetaGenome:
        regime_weights = {}
        n_species = len(species_ids)
        base_weight = 1.0 / n_species

        for regime in REGIME_TYPES:
            regime_weights[regime] = {sid: base_weight for sid in species_ids}

        return MetaGenome(genome_id=f"meta_founder_{datetime.now().strftime('%Y%m%d_%H%M%S')}", regime_weights=regime_weights)

    def _mutate(self, parent: MetaGenome, std: float) -> MetaGenome:
        new_weights = {}
        for regime, weights in parent.regime_weights.items():
            new_weights[regime] = {}
            for sid, w in weights.items():
                mutated = w + np.random.normal(0, std)
                mutated = max(0.01, min(0.50, mutated))
                new_weights[regime][sid] = mutated

            total = sum(new_weights[regime].values())
            if total > 0:
                new_weights[regime] = {sid: w / total for sid, w in new_weights[regime].items()}

        return MetaGenome(
            genome_id=f"meta_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{np.random.randint(10000):04d}",
            regime_weights=new_weights,
            generation=parent.generation + 1,
        )

    def _evaluate_fitness(
        self,
        genome: MetaGenome,
        niche_profiles: Dict[str, SpeciesNicheProfile],
        snapshot_history: pl.DataFrame = None,
    ) -> float:
        total_fitness = 0.0
        n_regimes = 0

        for regime, weights in genome.regime_weights.items():
            regime_fitness = 0.0
            for sid, w in weights.items():
                profile = niche_profiles.get(sid)
                if profile is None:
                    continue
                niche_score = profile.niche_scores.get(regime, 0.0)
                stability = profile.niche_stability
                regime_fitness += w * (niche_score * 0.7 + stability * 0.3)

            total_fitness += regime_fitness
            n_regimes += 1

        if n_regimes > 0:
            total_fitness /= n_regimes

        if snapshot_history is not None and not snapshot_history.is_empty():
            history_bonus = self._compute_history_bonus(genome, snapshot_history, niche_profiles)
            total_fitness = total_fitness * 0.7 + history_bonus * 0.3

        return total_fitness

    def _compute_history_bonus(
        self,
        genome: MetaGenome,
        snapshot_history: pl.DataFrame,
        niche_profiles: Dict[str, SpeciesNicheProfile],
    ) -> float:
        if "market_regime" not in snapshot_history.columns:
            return 0.0

        regimes = snapshot_history["market_regime"].unique().to_list()
        bonus = 0.0

        for regime in regimes:
            regime_rows = snapshot_history.filter(pl.col("market_regime") == regime)
            if regime_rows.is_empty():
                continue

            weights = genome.regime_weights.get(regime, {})
            if not weights:
                continue

            regime_bonus = 0.0
            for sid, w in weights.items():
                profile = niche_profiles.get(sid)
                if profile:
                    regime_bonus += w * profile.niche_scores.get(regime, 0.0)
            bonus += regime_bonus

        n_regimes = len(regimes) if regimes else 1
        return bonus / n_regimes

    def _save_meta_genome(self, genome: MetaGenome):
        meta_dir = PathGuard.get_project_root() / "storage" / "evolution" / "meta"
        PathGuard.ensure_dir(meta_dir)

        data = genome.to_dict()

        out_path = meta_dir / f"meta_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        PathGuard.write_bytes(out_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))

        latest_path = meta_dir / "latest.json"
        PathGuard.write_bytes(latest_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
        logger.info(f"  Saved meta genome to {out_path}")

    @staticmethod
    def load_latest_genome() -> Optional[MetaGenome]:
        latest_path = PathGuard.get_project_root() / "storage" / "evolution" / "meta" / "latest.json"
        if not latest_path.exists():
            return None
        try:
            data = json.loads(PathGuard.read_bytes(latest_path).decode("utf-8"))
            return MetaGenome.from_dict(data)
        except Exception:
            return None
