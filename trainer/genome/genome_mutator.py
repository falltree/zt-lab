"""
Genome Mutator - ACOS 2.1-6 基因变异器

ACOS 2.1-6 变异规则:
  - 变异概率: 5% (极低)
  - 仅替换为同生态位(niche)的Genome
  - 变异类型: replace_one, add_one, remove_one
  - 交叉: 两个Genome交换部分组件

变异策略保守: 只在同类中替换, 避免跨生态位污染。
"""
from __future__ import annotations

import random
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.genome.genome_registry import GenomeRegistry

logger = Logger.get_logger("genome_mutator", "trainhub")


class GenomeMutator:
    """ACOS 2.1-6 Genome Mutator — 保守变异策略"""

    DEFAULT_MUTATION_PROBABILITY = 0.05

    # Mutation type weights
    MUTATION_WEIGHTS = {
        "replace_one": 0.50,
        "add_one": 0.30,
        "remove_one": 0.20,
    }

    def __init__(self) -> None:
        self._registry = GenomeRegistry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mutate(self, genome_id: str) -> Optional[str]:
        """Mutate a single genome with 5% probability.

        Only replaces with a same-niche genome.  Returns None if mutation
        does not occur (95% chance) or no suitable replacement exists.

        Args:
            genome_id: Genome to potentially mutate.

        Returns:
            New genome_id if mutation occurred, else None.
        """
        df = self._registry.load()
        if df.is_empty():
            logger.warning("Registry is empty, cannot mutate")
            return None

        # Find the target genome
        target = df.filter(pl.col("genome_id") == genome_id)
        if target.is_empty():
            logger.warning(f"Genome {genome_id} not found")
            return None

        # 5% mutation probability
        if random.random() > self.DEFAULT_MUTATION_PROBABILITY:
            return None

        # Select mutation type
        mut_type = self._select_mutation_type()

        # Get same-niche candidates
        candidates = self._get_same_niche_candidates(df, target)
        if candidates.is_empty():
            logger.debug(f"No same-niche candidates for {genome_id}")
            return None

        # Apply mutation
        if mut_type == "replace_one":
            return self._mutate_replace_one(genome_id, target, candidates)
        elif mut_type == "add_one":
            return self._mutate_add_one(genome_id, target, candidates)
        elif mut_type == "remove_one":
            return self._mutate_remove_one(genome_id, target, candidates)

        return None

    def mutate_batch(
        self, genome_ids: list[str], probability: float = 0.05
    ) -> list[str]:
        """Mutate a batch of genomes.

        Args:
            genome_ids: List of genome IDs to potentially mutate.
            probability: Mutation probability per genome (default 5%).

        Returns:
            List of new genome_ids from successful mutations.
        """
        new_ids: list[str] = []
        mutated_count = 0

        for gid in genome_ids:
            # Override probability for this batch
            if random.random() > probability:
                continue

            result = self.mutate(gid)
            if result is not None:
                new_ids.append(result)
                mutated_count += 1

        logger.info(
            f"Batch mutation: {mutated_count}/{len(genome_ids)} genomes mutated"
        )
        return new_ids

    def crossover(self, genome_id_1: str, genome_id_2: str) -> str:
        """Crossover two genomes to produce an offspring.

        Takes components from both parents and creates a new genome
        with combined expression and averaged fitness.

        Args:
            genome_id_1: First parent genome.
            genome_id_2: Second parent genome.

        Returns:
            genome_id of the offspring.
        """
        df = self._registry.load()

        parent1 = df.filter(pl.col("genome_id") == genome_id_1)
        parent2 = df.filter(pl.col("genome_id") == genome_id_2)

        if parent1.is_empty() or parent2.is_empty():
            logger.warning("One or both parents not found for crossover")
            return ""

        p1 = parent1.row(0, named=True)
        p2 = parent2.row(0, named=True)

        # Crossover expression: combine components
        expr1 = str(p1.get("expression", ""))
        expr2 = str(p2.get("expression", ""))

        # Split expressions into components and merge
        parts1 = set(expr1.split("+")) if expr1 else set()
        parts2 = set(expr2.split("+")) if expr2 else set()

        # Take random subset from each parent
        p1_parts = list(parts1)
        p2_parts = list(parts2)

        if p1_parts:
            n_from_p1 = max(1, len(p1_parts) // 2)
            selected_p1 = random.sample(p1_parts, min(n_from_p1, len(p1_parts)))
        else:
            selected_p1 = []

        if p2_parts:
            n_from_p2 = max(1, len(p2_parts) // 2)
            selected_p2 = random.sample(p2_parts, min(n_from_p2, len(p2_parts)))
        else:
            selected_p2 = []

        combined_parts = sorted(set(selected_p1 + selected_p2))
        new_expression = "+".join(combined_parts) if combined_parts else ""

        # Determine new genome type
        n_parts = len(combined_parts)
        if n_parts <= 2:
            new_type = "event"
        elif n_parts == 3:
            new_type = "combo_event"
        else:
            new_type = "composite"

        # Average fitness
        f1 = float(p1.get("fitness_score", 0.0))
        f2 = float(p2.get("fitness_score", 0.0))
        avg_fitness = (f1 + f2) / 2.0

        # Average dual scores
        sv1 = float(p1.get("survival_score", 0.0))
        sv2 = float(p2.get("survival_score", 0.0))
        pv1 = float(p1.get("performance_score", 0.0))
        pv2 = float(p2.get("performance_score", 0.0))

        # Determine generation (max of parents + 1)
        gen1 = int(p1.get("generation", 0))
        gen2 = int(p2.get("generation", 0))
        new_generation = max(gen1, gen2) + 1

        # Context from parents (prefer higher-fitness parent)
        context_parent = p1 if f1 >= f2 else p2

        # Source factor from first component
        source_factor = combined_parts[0].split("_")[0] if combined_parts else ""

        offspring_data = {
            "source_factor": source_factor,
            "genome_type": new_type,
            "expression": new_expression,
            "complexity": min(n_parts, 5) if n_parts > 0 else 1,
            "fitness_score": avg_fitness,
            "status": "active",
            "generation": new_generation,
            "parent_genome": f"{genome_id_1}+{genome_id_2}",
            "species_id": str(context_parent.get("species_id", "")),
            "combo_event_id": "",
            "context_signature": str(context_parent.get("context_signature", "")),
            "theme_context": str(context_parent.get("theme_context", "")),
            "style_context": str(context_parent.get("style_context", "")),
            "cap_context": str(context_parent.get("cap_context", "")),
            "regime_context": str(context_parent.get("regime_context", "")),
            "semantic_label": "",
            "semantic_description": f"Crossover of {genome_id_1} and {genome_id_2}",
            "survival_score": (sv1 + sv2) / 2.0,
            "performance_score": (pv1 + pv2) / 2.0,
        }

        new_id = self._registry.register(offspring_data)
        logger.info(
            f"Crossover: {genome_id_1} × {genome_id_2} → {new_id} "
            f"(gen={new_generation}, expr='{new_expression}')"
        )
        return new_id

    # ------------------------------------------------------------------
    # Internal: Mutation Types
    # ------------------------------------------------------------------

    def _mutate_replace_one(
        self,
        genome_id: str,
        target: pl.DataFrame,
        candidates: pl.DataFrame,
    ) -> Optional[str]:
        """Replace one component in the genome's expression.

        Args:
            genome_id: Original genome.
            target: Single-row DataFrame of the target genome.
            candidates: Same-niche candidate genomes.

        Returns:
            New genome_id or None.
        """
        row = target.row(0, named=True)
        expression = str(row.get("expression", ""))
        parts = expression.split("+") if expression else []

        if not parts:
            return None

        # Pick a random component to replace
        idx_to_replace = random.randint(0, len(parts) - 1)

        # Pick a replacement from candidates
        candidate_exprs = candidates.select("expression").to_series().to_list()
        candidate_parts = []
        for expr in candidate_exprs:
            if expr:
                candidate_parts.extend(expr.split("+"))

        if not candidate_parts:
            return None

        replacement = random.choice(candidate_parts)
        new_parts = parts.copy()
        new_parts[idx_to_replace] = replacement
        new_expression = "+".join(sorted(set(new_parts)))

        return self._create_mutated_genome(
            genome_id, row, new_expression, "replace_one"
        )

    def _mutate_add_one(
        self,
        genome_id: str,
        target: pl.DataFrame,
        candidates: pl.DataFrame,
    ) -> Optional[str]:
        """Add one component from a same-niche genome.

        Args:
            genome_id: Original genome.
            target: Single-row DataFrame of the target genome.
            candidates: Same-niche candidate genomes.

        Returns:
            New genome_id or None.
        """
        row = target.row(0, named=True)
        expression = str(row.get("expression", ""))
        parts = set(expression.split("+")) if expression else set()

        # Get a component from candidates
        candidate_exprs = candidates.select("expression").to_series().to_list()
        candidate_parts = []
        for expr in candidate_exprs:
            if expr:
                candidate_parts.extend(expr.split("+"))

        if not candidate_parts:
            return None

        addition = random.choice(candidate_parts)
        if addition in parts:
            return None  # Already present

        new_parts = sorted(parts | {addition})

        # Limit to 3 components (no 4+ combos per ACOS rules)
        if len(new_parts) > 3:
            return None

        new_expression = "+".join(new_parts)
        return self._create_mutated_genome(
            genome_id, row, new_expression, "add_one"
        )

    def _mutate_remove_one(
        self,
        genome_id: str,
        target: pl.DataFrame,
        candidates: pl.DataFrame,
    ) -> Optional[str]:
        """Remove one component from the genome's expression.

        Args:
            genome_id: Original genome.
            target: Single-row DataFrame of the target genome.
            candidates: Same-niche candidate genomes (unused for remove).

        Returns:
            New genome_id or None.
        """
        row = target.row(0, named=True)
        expression = str(row.get("expression", ""))
        parts = expression.split("+") if expression else []

        if len(parts) <= 1:
            return None  # Cannot remove from single-component

        # Remove a random component
        idx_to_remove = random.randint(0, len(parts) - 1)
        new_parts = [p for i, p in enumerate(parts) if i != idx_to_remove]

        if not new_parts:
            return None

        new_expression = "+".join(sorted(new_parts))
        return self._create_mutated_genome(
            genome_id, row, new_expression, "remove_one"
        )

    # ------------------------------------------------------------------
    # Internal: Helpers
    # ------------------------------------------------------------------

    def _select_mutation_type(self) -> str:
        """Select a mutation type based on weights.

        Returns:
            One of 'replace_one', 'add_one', 'remove_one'.
        """
        types = list(self.MUTATION_WEIGHTS.keys())
        weights = list(self.MUTATION_WEIGHTS.values())
        return random.choices(types, weights=weights, k=1)[0]

    def _get_same_niche_candidates(
        self, df: pl.DataFrame, target: pl.DataFrame
    ) -> pl.DataFrame:
        """Find genomes in the same niche as the target.

        Same niche = same context_signature or same species_id.

        Args:
            df: Full registry DataFrame.
            target: Single-row DataFrame of the target genome.

        Returns:
            DataFrame of candidate genomes (excluding target).
        """
        row = target.row(0, named=True)
        target_id = row.get("genome_id", "")
        context_sig = str(row.get("context_signature", ""))
        species_id = str(row.get("species_id", ""))

        # Filter active genomes, exclude self
        candidates = df.filter(
            (pl.col("status") == "active")
            & (pl.col("genome_id") != target_id)
        )

        if candidates.is_empty():
            return candidates

        # Same niche: matching context_signature or species_id
        conditions = pl.lit(False)
        if context_sig:
            conditions = conditions | (pl.col("context_signature") == context_sig)
        if species_id:
            conditions = conditions | (pl.col("species_id") == species_id)

        # If no specific context, use all active as candidates
        if not context_sig and not species_id:
            return candidates

        matched = candidates.filter(conditions)
        if matched.is_empty():
            # Fallback: use all active candidates
            return candidates

        return matched

    def _create_mutated_genome(
        self,
        parent_id: str,
        parent_row: dict,
        new_expression: str,
        mutation_type: str,
    ) -> str:
        """Register a new mutated genome.

        Args:
            parent_id: Parent genome ID.
            parent_row: Parent genome row as dict.
            new_expression: New expression string.
            mutation_type: Type of mutation performed.

        Returns:
            New genome_id.
        """
        n_parts = len(new_expression.split("+")) if new_expression else 1

        # Determine new type
        if n_parts <= 2:
            new_type = "event"
        elif n_parts == 3:
            new_type = "combo_event"
        else:
            new_type = "composite"

        # Generation increments
        parent_gen = int(parent_row.get("generation", 0))

        # Source factor from first component
        source_factor = new_expression.split("+")[0].split("_")[0] if new_expression else ""

        mutated_data = {
            "source_factor": source_factor,
            "genome_type": new_type,
            "expression": new_expression,
            "complexity": min(n_parts, 5) if n_parts > 0 else 1,
            "fitness_score": 0.0,  # Will be evaluated later
            "status": "active",
            "generation": parent_gen + 1,
            "parent_genome": parent_id,
            "species_id": str(parent_row.get("species_id", "")),
            "combo_event_id": "",
            "context_signature": str(parent_row.get("context_signature", "")),
            "theme_context": str(parent_row.get("theme_context", "")),
            "style_context": str(parent_row.get("style_context", "")),
            "cap_context": str(parent_row.get("cap_context", "")),
            "regime_context": str(parent_row.get("regime_context", "")),
            "semantic_label": "",
            "semantic_description": f"{mutation_type} mutation from {parent_id}",
            "survival_score": 0.0,
            "performance_score": 0.0,
        }

        new_id = self._registry.register(mutated_data)
        logger.info(
            f"Mutation ({mutation_type}): {parent_id} → {new_id} "
            f"(gen={parent_gen + 1}, expr='{new_expression}')"
        )
        return new_id
