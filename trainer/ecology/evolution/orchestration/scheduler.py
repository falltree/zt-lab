"""Evolution Scheduler - 演化调度器。

编排完整的演化流程:
Population Init → Genome Gen → Evaluate (Replay+Fitness) →
Selection → Crossover → Mutation → New Generation →
Champion Selection → Shadow Validation → Promotion/Retirement
"""
import polars as pl
from typing import Dict, List, Optional
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.population.initialize import PopulationInitializer
from trainer.ecology.evolution.population.archive_loader import ArchiveLoader
from trainer.ecology.evolution.crossover.orthogonal import OrthogonalCrossover
from trainer.ecology.evolution.mutation.adaptive import AdaptiveMutator
from trainer.ecology.evolution.selection.tournament import TournamentSelection
from trainer.ecology.evolution.selection.elitism import ElitismSelection
from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
from trainer.ecology.evolution.champion.archive import ChampionArchive
from trainer.ecology.evolution.champion.shadow_validation import ShadowValidation
from trainer.ecology.evolution.runtime.configs import EvolutionConfigs
from trainer.ecology.evolution.runtime.metadata import EvolutionMetadata
from core.logger import Logger

logger = Logger.get_logger("evolution_scheduler", "trainhub")


class EvolutionScheduler:
    """演化调度器 - 编排完整演化流程"""

    @classmethod
    def run_evolution(cls, config: Dict = None) -> Dict:
        """运行完整演化流程。

        Args:
            config: 演化配置 (population_size, n_generations, etc.)

        Returns:
            演化结果摘要
        """
        cfg = EvolutionConfigs.from_dict(config or {})
        meta = EvolutionMetadata(epoch_id=cfg.epoch_id)

        logger.info(f"{'='*60}")
        logger.info(f" Evolution Epoch: {cfg.epoch_id}")
        logger.info(f" Population: {cfg.population_size}, Generations: {cfg.n_generations}")
        logger.info(f"{'='*60}")

        # Step 1: Load elites from archive
        elites = ArchiveLoader.load_elites(max_count=5)
        logger.info(f"Step 1: Loaded {len(elites)} elites from archive")

        # Step 2: Initialize population (1-4-5 golden ratio)
        population = PopulationInitializer.initialize(
            pop_size=cfg.population_size, elites=elites
        )
        logger.info(f"Step 2: Initialized population of {len(population)}")

        # Step 3: Load CS and Label data (shared across all evaluations)
        logger.info(f"Step 3: Loading CS and Label data...")
        cs_df = EvaluationPipeline._load_cs_data()
        label_df = EvaluationPipeline._load_label_data()
        logger.info(f"  CS: {cs_df.shape[0]} rows, Label: {label_df.shape[0]} rows")

        # Step 3.5: Build Fragment Cache for replay acceleration
        rank_caches = {}
        try:
            from trainer.ecology.evolution.replay.fragment_cache import FragmentCache
            logger.info(f"Step 3.5: Building Fragment Cache...")
            rank_caches = FragmentCache.build_cache_for_epoch(cs_df)
            logger.info(f"  Built {len(rank_caches)} rank caches")
        except Exception as e:
            logger.warning(f"  Fragment Cache build failed (non-critical): {e}")

        # Evolution loop
        best_fitness_history = []
        stagnation = 0

        for gen in range(cfg.n_generations):
            # Step 4-8: Evaluate fitness using real Replay+Fitness
            EvaluationPipeline.evaluate_population(population, cs_df, label_df)

            fitnesses = [g.fitness_score for g in population]
            gen_best = max(fitnesses)
            gen_avg = sum(fitnesses) / len(fitnesses)
            best_fitness_history.append(gen_best)

            # Track stagnation
            if gen > 0 and gen_best <= best_fitness_history[-2] * 1.001:
                stagnation += 1
            else:
                stagnation = 0

            # Log generation summary
            diversity = 0.0
            try:
                from trainer.ecology.evolution.fitness.diversity_penalty import DiversityPenalty
                diversity = DiversityPenalty.compute_population_diversity(population)
            except Exception:
                pass
            logger.info(f"  Gen {gen+1}/{cfg.n_generations}: "
                       f"best={gen_best:.4f} avg={gen_avg:.4f} "
                       f"stagnation={stagnation} diversity={diversity:.3f}")

            # Step 9-12: Create next generation
            if gen < cfg.n_generations - 1:
                population = cls._next_generation(population, stagnation, cfg, gen, cfg.n_generations)

        # Step 13: Champion selection
        best_genome = max(population, key=lambda g: g.fitness_score)
        logger.info(f"\n  Champion: {best_genome.genome_id} fitness={best_genome.fitness_score:.4f}")
        if best_genome.fitness_details:
            logger.info(f"  Details: {best_genome.fitness_details}")

        # Step 14: Shadow validation
        shadow_ok = ShadowValidation.validate(best_genome)

        # Step 15: Archive
        ChampionArchive.save_challenger(best_genome)
        if shadow_ok:
            logger.info(f"  Shadow validation passed, challenger ready for promotion")

        # Save metadata
        meta.generations = cfg.n_generations
        meta.best_fitness = best_genome.fitness_score
        meta.save()

        return {
            "epoch_id": cfg.epoch_id,
            "champion": best_genome,
            "best_fitness": best_genome.fitness_score,
            "fitness_history": best_fitness_history,
            "shadow_ok": shadow_ok,
            "n_generations": cfg.n_generations,
            "population_size": cfg.population_size,
        }

    @classmethod
    def _next_generation(cls, population: List[Genome], stagnation: int,
                          cfg, current_generation: int = 0,
                          total_generations: int = 1) -> List[Genome]:
        """生成下一代"""
        # Elite preservation
        elites = ElitismSelection.select(population)

        # Selection for breeding
        n_breed = cfg.population_size - len(elites)
        parents = TournamentSelection.select(population, n_breed * 2)

        # Crossover + Mutation
        children = []
        for i in range(0, len(parents) - 1, 2):
            child_a, child_b = OrthogonalCrossover.crossover(parents[i], parents[i + 1])
            child_a = AdaptiveMutator.mutate(child_a, stagnation_generations=stagnation,
                                              current_generation=current_generation,
                                              total_generations=total_generations)
            child_b = AdaptiveMutator.mutate(child_b, stagnation_generations=stagnation,
                                              current_generation=current_generation,
                                              total_generations=total_generations)
            children.extend([child_a, child_b])

        # Combine elites + children
        new_population = elites + children[:cfg.population_size - len(elites)]

        return new_population
