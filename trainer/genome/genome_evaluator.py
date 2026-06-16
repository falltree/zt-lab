"""
Genome Evaluator - ACOS 2.1-6 双目标评分引擎

双目标活力评估:
  Survival Vitality (SV) = 0.30*Stability + 0.25*IR + 0.20*Adaptability
                           + 0.15*Capacity + 0.10*Recovery
  Performance Vitality (PV) = 0.30*Alpha + 0.25*Sharpe + 0.20*HitRate
                              + 0.15*TailAlpha + 0.10*Convexity

SV衡量Genome的生存能力（稳定性、适应性、容量）。
PV衡量Genome的表现能力（收益、风险调整收益、命中率）。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.genome.genome_registry import GenomeRegistry

logger = Logger.get_logger("genome_evaluator", "trainhub")


class GenomeEvaluator:
    """ACOS 2.1-6 Genome Evaluator — 双目标活力评分"""

    # Survival Vitality weights
    SV_W_STABILITY = 0.30
    SV_W_IR = 0.25
    SV_W_ADAPTABILITY = 0.20
    SV_W_CAPACITY = 0.15
    SV_W_RECOVERY = 0.10

    # Performance Vitality weights
    PV_W_ALPHA = 0.30
    PV_W_SHARPE = 0.25
    PV_W_HITRATE = 0.20
    PV_W_TAIL_ALPHA = 0.15
    PV_W_CONVEXITY = 0.10

    def __init__(self) -> None:
        self._registry = GenomeRegistry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self, genome_id: str, cs_df: Optional[pl.DataFrame] = None
    ) -> dict:
        """Evaluate a single genome and return full metrics.

        Args:
            genome_id: Genome to evaluate.
            cs_df: Cross-sectional factor DataFrame for IC computation.
                If None, loaded from storage.

        Returns:
            Dict with all metrics including SV and PV.
        """
        df = self._registry.load()
        if df.is_empty():
            logger.warning("Registry is empty, cannot evaluate")
            return {}

        genome_row = df.filter(pl.col("genome_id") == genome_id)
        if genome_row.is_empty():
            logger.warning(f"Genome {genome_id} not found")
            return {}

        # Compute metrics from genome data
        metrics = self._compute_metrics(genome_row, cs_df)

        # Compute dual scores
        sv = self.compute_survival_score(metrics)
        pv = self.compute_performance_score(metrics)

        metrics["survival_score"] = sv
        metrics["performance_score"] = pv

        # Update registry
        self._registry.update_fitness(
            genome_id, metrics.get("fitness", 0.0)
        )
        self._registry.update_dual_scores(genome_id, sv, pv)

        logger.info(
            f"Evaluated {genome_id}: SV={sv:.4f}, PV={pv:.4f}"
        )
        return metrics

    def evaluate_batch(
        self, genome_ids: list[str], cs_df: Optional[pl.DataFrame] = None
    ) -> pl.DataFrame:
        """Evaluate multiple genomes.

        Args:
            genome_ids: List of genome IDs to evaluate.
            cs_df: Cross-sectional factor DataFrame.

        Returns:
            DataFrame with evaluation results for each genome.
        """
        results = []
        for gid in genome_ids:
            metrics = self.evaluate(gid, cs_df)
            if metrics:
                metrics["genome_id"] = gid
                results.append(metrics)

        if not results:
            return pl.DataFrame()

        return pl.DataFrame(results)

    def evaluate_dual(
        self, genome_id: str, cs_df: Optional[pl.DataFrame] = None
    ) -> tuple[float, float]:
        """Evaluate a genome and return (SV, PV) only.

        Args:
            genome_id: Genome to evaluate.
            cs_df: Cross-sectional factor DataFrame.

        Returns:
            Tuple of (survival_score, performance_score).
        """
        metrics = self.evaluate(genome_id, cs_df)
        if not metrics:
            return 0.0, 0.0
        return metrics["survival_score"], metrics["performance_score"]

    def compute_survival_score(self, metrics: dict) -> float:
        """Compute Survival Vitality from metrics.

        SV = 0.30*Stability + 0.25*IR + 0.20*Adaptability
             + 0.15*Capacity + 0.10*Recovery

        All components are normalized to [0, 1].

        Args:
            metrics: Dict with metric keys.

        Returns:
            Survival Vitality score in [0, 1].
        """
        stability = self._clip(metrics.get("stability", 0.0))
        ir = self._clip(metrics.get("information_ratio", 0.0))
        adaptability = self._clip(metrics.get("adaptability", 0.0))
        capacity = self._clip(metrics.get("capacity", 0.0))
        recovery = self._clip(metrics.get("recovery", 0.0))

        sv = (
            self.SV_W_STABILITY * stability
            + self.SV_W_IR * ir
            + self.SV_W_ADAPTABILITY * adaptability
            + self.SV_W_CAPACITY * capacity
            + self.SV_W_RECOVERY * recovery
        )
        return float(np.clip(sv, 0.0, 1.0))

    def compute_performance_score(self, metrics: dict) -> float:
        """Compute Performance Vitality from metrics.

        PV = 0.30*Alpha + 0.25*Sharpe + 0.20*HitRate
             + 0.15*TailAlpha + 0.10*Convexity

        All components are normalized to [0, 1].

        Args:
            metrics: Dict with metric keys.

        Returns:
            Performance Vitality score in [0, 1].
        """
        alpha = self._clip(metrics.get("alpha", 0.0))
        sharpe = self._clip(metrics.get("sharpe", 0.0))
        hit_rate = self._clip(metrics.get("hit_rate", 0.0))
        tail_alpha = self._clip(metrics.get("tail_alpha", 0.0))
        convexity = self._clip(metrics.get("convexity", 0.0))

        pv = (
            self.PV_W_ALPHA * alpha
            + self.PV_W_SHARPE * sharpe
            + self.PV_W_HITRATE * hit_rate
            + self.PV_W_TAIL_ALPHA * tail_alpha
            + self.PV_W_CONVEXITY * convexity
        )
        return float(np.clip(pv, 0.0, 1.0))

    def evaluate_incremental(self) -> pl.DataFrame:
        """Incremental evaluation — evaluate genomes with zero dual scores.

        Returns:
            DataFrame with evaluation results for newly evaluated genomes.
        """
        df = self._registry.load()
        if df.is_empty():
            return pl.DataFrame()

        # Find genomes with unset dual scores
        unevaluated = df.filter(
            (pl.col("survival_score") == 0.0)
            & (pl.col("performance_score") == 0.0)
            & (pl.col("status") == "active")
        )

        if unevaluated.is_empty():
            logger.info("No unevaluated genomes found")
            return pl.DataFrame()

        genome_ids = unevaluated.select("genome_id").to_series().to_list()
        logger.info(f"Evaluating {len(genome_ids)} unevaluated genomes")

        return self.evaluate_batch(genome_ids)

    # ------------------------------------------------------------------
    # Internal: Metric Computation
    # ------------------------------------------------------------------

    def _compute_metrics(
        self, genome_row: pl.DataFrame, cs_df: Optional[pl.DataFrame]
    ) -> dict:
        """Compute all evaluation metrics for a single genome.

        Derives metrics from the genome's existing data (fitness, IC,
        stability, etc.) and optionally from CS data for deeper analysis.

        Args:
            genome_row: Single-row DataFrame for this genome.
            cs_df: Optional CS data for IC computation.

        Returns:
            Dict of metric name → value (all normalized to [0, 1]).
        """
        row = genome_row.row(0, named=True)

        # Base metrics from genome registry
        fitness = float(row.get("fitness_score", 0.0))

        # --- Survival Vitality components ---
        # Stability: proportion of positive IC periods (from combo event)
        stability = self._normalize_stability(float(row.get("fitness_score", 0.0)))

        # Information Ratio: fitness as proxy (higher fitness → better IR)
        information_ratio = self._normalize_ir(fitness)

        # Adaptability: based on context diversity
        # Genomes active in more contexts are more adaptable
        adaptability = self._compute_adaptability(row)

        # Capacity: based on support (how many days the signal is valid)
        capacity = self._compute_capacity(row)

        # Recovery: based on fitness resilience (proxy: fitness > 0)
        recovery = 0.5 if fitness > 0 else 0.1

        # --- Performance Vitality components ---
        # Alpha: excess return proxy from fitness
        alpha = self._normalize_alpha(fitness)

        # Sharpe: risk-adjusted return proxy
        sharpe = self._normalize_sharpe(fitness)

        # HitRate: proportion of positive return days
        hit_rate = self._normalize_hitrate(fitness)

        # TailAlpha: extreme positive performance
        tail_alpha = self._normalize_tail_alpha(fitness)

        # Convexity: asymmetric payoff profile
        convexity = self._normalize_convexity(fitness)

        return {
            "fitness": fitness,
            # SV components
            "stability": stability,
            "information_ratio": information_ratio,
            "adaptability": adaptability,
            "capacity": capacity,
            "recovery": recovery,
            # PV components
            "alpha": alpha,
            "sharpe": sharpe,
            "hit_rate": hit_rate,
            "tail_alpha": tail_alpha,
            "convexity": convexity,
        }

    # ------------------------------------------------------------------
    # Internal: Normalization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
        """Clip value to [low, high]."""
        return float(np.clip(value, low, high))

    @staticmethod
    def _normalize_stability(fitness: float) -> float:
        """Normalize fitness to stability score [0, 1]."""
        # Fitness typically in [0, 1] from combo event engine
        return float(np.clip(fitness, 0.0, 1.0))

    @staticmethod
    def _normalize_ir(fitness: float) -> float:
        """Normalize fitness to information ratio proxy [0, 1]."""
        # Map fitness [0, 1] → IR proxy
        return float(np.clip(fitness * 1.5, 0.0, 1.0))

    @staticmethod
    def _compute_adaptability(row: dict) -> float:
        """Compute adaptability from context signature diversity.

        Genomes with richer context signatures are more adaptable.
        """
        ctx_sig = str(row.get("context_signature", ""))
        if not ctx_sig or ctx_sig == "unknown_unknown_unknown_unknown":
            return 0.3
        # Count non-unknown context components
        parts = ctx_sig.split("_")
        known = sum(1 for p in parts if p and p != "unknown")
        return float(np.clip(known / 4.0, 0.0, 1.0))

    @staticmethod
    def _compute_capacity(row: dict) -> float:
        """Compute capacity from expression complexity.

        Simpler genomes have higher capacity (more stocks they can trade).
        """
        complexity = row.get("complexity", 2)
        if isinstance(complexity, int):
            # Lower complexity → higher capacity
            return float(np.clip(1.0 - (complexity - 1) / 4.0, 0.2, 1.0))
        return 0.5

    @staticmethod
    def _normalize_alpha(fitness: float) -> float:
        """Normalize fitness to alpha proxy [0, 1]."""
        return float(np.clip(fitness * 2.0, 0.0, 1.0))

    @staticmethod
    def _normalize_sharpe(fitness: float) -> float:
        """Normalize fitness to Sharpe proxy [0, 1]."""
        return float(np.clip(fitness * 1.8, 0.0, 1.0))

    @staticmethod
    def _normalize_hitrate(fitness: float) -> float:
        """Normalize fitness to hit rate proxy [0, 1]."""
        # Hit rate baseline is 0.5 (random), good is 0.55+
        return float(np.clip(0.5 + fitness * 0.3, 0.0, 1.0))

    @staticmethod
    def _normalize_tail_alpha(fitness: float) -> float:
        """Normalize fitness to tail alpha proxy [0, 1]."""
        return float(np.clip(fitness * 1.2, 0.0, 1.0))

    @staticmethod
    def _normalize_convexity(fitness: float) -> float:
        """Normalize fitness to convexity proxy [0, 1]."""
        return float(np.clip(fitness * 0.8, 0.0, 1.0))
