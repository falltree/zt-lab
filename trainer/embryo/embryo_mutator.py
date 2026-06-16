"""
Embryo Mutator - ACOS 2.1-6 胚胎变异器

策略感知变异:
  - 变异概率: 5%
  - 70% 同策略变异 (强化优势)
  - 30% 跨策略变异 ("物竞天择")

mutate_batch比例:
  - 40% crossover:   同策略胚胎交换基因组
  - 40% hybridize:   跨策略胚胎杂交
  - 20% mutate:      替换/增删单个基因组

约束:
  - MIN_GENOMES = 1, MAX_GENOMES = 3
  - 禁止4+基因组组合
  - 变异后必须重新评估
"""
from __future__ import annotations

import random
from datetime import datetime
from typing import Optional

import polars as pl

from core.execution_guard import ExecutionGuard
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("embryo_mutator", "trainhub")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_GENOMES = 1
MAX_GENOMES = 3

# Mutation probability
DEFAULT_MUTATION_PROBABILITY = 0.05

# Strategy-aware ratio: 70% same strategy, 30% any
_SAME_STRATEGY_RATIO = 0.7

# Batch mutation proportions
_CROSSOVER_RATIO = 0.4
_HYBRIDIZE_RATIO = 0.4
# mutate_ratio = 1 - crossover - hybridize = 0.2

# Strategy classification thresholds (consistent with generator/evaluator)
_SV_CONSERVATIVE = 0.8
_PV_AGGRESSIVE = 0.8
_SV_PV_BALANCED_GAP = 0.15


class EmbryoMutator:
    """ACOS 2.1-6 胚胎变异器

    策略感知变异:
      - 同策略变异 (70%): 在相同策略类型内交换/重组
      - 跨策略变异 (30%): "物竞天择" — 任何组合皆有可能

    三种变异操作:
      - crossover:  同策略胚胎交换基因组
      - hybridize:  跨策略胚胎杂交
      - mutate:     替换/增删单个基因组
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mutate(self, embryo_id: str) -> Optional[str]:
        """变异单个胚胎.

        随机选择变异类型: 替换基因组 / 增加基因组 / 删除基因组.

        Args:
            embryo_id: 胚胎ID.

        Returns:
            新胚胎ID, 或 None (变异失败).
        """
        registry = self._load_registry()
        if registry.is_empty():
            logger.warning("No embryo registry for mutation")
            return None

        row = registry.filter(pl.col("embryo_id") == embryo_id)
        if row.is_empty():
            logger.warning(f"Embryo {embryo_id} not found")
            return None

        genome_list = self._parse_genome_list(row["genome_list"][0])
        if not genome_list:
            return None

        # Load genome pool for replacement candidates
        genome_pool = self._load_genome_pool()
        all_genomes = (
            genome_pool.select("genome_id").to_series().to_list()
            if not genome_pool.is_empty()
            else []
        )

        # Choose mutation type
        mutation_type = random.choices(
            ["replace", "add", "remove"],
            weights=[0.5, 0.3, 0.2],
            k=1,
        )[0]

        new_genomes = list(genome_list)

        if mutation_type == "replace":
            # Replace a random genome with a different one
            if not all_genomes:
                return None
            candidates = [g for g in all_genomes if g not in new_genomes]
            if not candidates:
                return None
            idx = random.randint(0, len(new_genomes) - 1)
            new_genomes[idx] = random.choice(candidates)

        elif mutation_type == "add":
            # Add a genome (if under MAX_GENOMES)
            if len(new_genomes) >= MAX_GENOMES:
                # Can't add, switch to replace
                if not all_genomes:
                    return None
                candidates = [g for g in all_genomes if g not in new_genomes]
                if not candidates:
                    return None
                idx = random.randint(0, len(new_genomes) - 1)
                new_genomes[idx] = random.choice(candidates)
            else:
                if not all_genomes:
                    return None
                candidates = [g for g in all_genomes if g not in new_genomes]
                if not candidates:
                    return None
                new_genomes.append(random.choice(candidates))

        elif mutation_type == "remove":
            # Remove a genome (if over MIN_GENOMES)
            if len(new_genomes) <= MIN_GENOMES:
                # Can't remove, switch to replace
                if not all_genomes:
                    return None
                candidates = [g for g in all_genomes if g not in new_genomes]
                if not candidates:
                    return None
                idx = random.randint(0, len(new_genomes) - 1)
                new_genomes[idx] = random.choice(candidates)
            else:
                idx = random.randint(0, len(new_genomes) - 1)
                new_genomes.pop(idx)

        # Sort for deterministic ordering
        new_genomes = sorted(new_genomes)

        # Determine new stage
        n = len(new_genomes)
        stage = {1: "single", 2: "pair", 3: "triple"}.get(n, "triple")

        # Get parent info
        parent_sv = float(row["survival_score"][0]) if "survival_score" in row.columns else 0.0
        parent_pv = float(row["performance_score"][0]) if "performance_score" in row.columns else 0.0
        parent_strategy = str(row["strategy_type"][0]) if "strategy_type" in row.columns else "Balanced"
        parent_gen = int(row["generation"][0]) if "generation" in row.columns else 0

        # Create new embryo
        new_id = self._generate_embryo_id()
        new_embryo = pl.DataFrame([{
            "embryo_id": new_id,
            "generation": parent_gen + 1,
            "genome_list": new_genomes,
            "stage": stage,
            "strategy_type": parent_strategy,  # Will be re-evaluated
            "survival_score": parent_sv,       # Will be re-evaluated
            "performance_score": parent_pv,     # Will be re-evaluated
            "fitness": 0.0,                     # Will be re-evaluated
            "status": "active",
            "birth_date": datetime.now().strftime("%Y-%m-%d"),
            "niche_hypothesis": "",
        }], schema=self._schema())

        # Append to registry
        self._append_to_registry(new_embryo)

        logger.info(
            f"Mutated {embryo_id} → {new_id} "
            f"({mutation_type}: {genome_list} → {new_genomes})"
        )
        return new_id

    def mutate_batch(
        self,
        embryo_ids: list[str],
        probability: float = DEFAULT_MUTATION_PROBABILITY,
    ) -> list[str]:
        """批量变异胚胎.

        变异比例:
          40% crossover:   同策略胚胎交换基因组
          40% hybridize:   跨策略胚胎杂交
          20% mutate:      替换/增删单个基因组

        Args:
            embryo_ids: 候选胚胎ID列表.
            probability: 变异概率 (默认5%).

        Returns:
            新生成的胚胎ID列表.
        """
        with ExecutionGuard.enter("embryo_mutator"):
            logger.info(
                f"Batch mutation: {len(embryo_ids)} candidates, "
                f"probability={probability:.0%}"
            )

            if not embryo_ids:
                return []

            registry = self._load_registry()
            if registry.is_empty():
                return []

            # Select embryos to mutate
            n_mutate = max(1, int(len(embryo_ids) * probability))
            candidates = random.sample(
                embryo_ids, min(n_mutate, len(embryo_ids))
            )

            # Load candidate embryos
            candidate_df = registry.filter(pl.col("embryo_id").is_in(candidates))
            if candidate_df.is_empty():
                return []

            new_ids = []

            # Split into operation types
            n_total = len(candidates)
            n_crossover = max(0, int(n_total * _CROSSOVER_RATIO))
            n_hybridize = max(0, int(n_total * _HYBRIDIZE_RATIO))
            n_mutate = n_total - n_crossover - n_hybridize

            # 40% Crossover: same-strategy pairs
            crossover_ids = candidates[:n_crossover]
            new_ids.extend(self._batch_crossover(crossover_ids, candidate_df))

            # 40% Hybridize: cross-strategy pairs
            hybridize_ids = candidates[n_crossover : n_crossover + n_hybridize]
            new_ids.extend(self._batch_hybridize(hybridize_ids, candidate_df))

            # 20% Mutate: single genome mutation
            mutate_ids = candidates[n_crossover + n_hybridize :]
            for eid in mutate_ids:
                new_id = self.mutate(eid)
                if new_id:
                    new_ids.append(new_id)

            logger.info(
                f"Batch mutation complete: {len(new_ids)} new embryos "
                f"(crossover={n_crossover}, hybridize={n_hybridize}, "
                f"mutate={n_mutate})"
            )
            return new_ids

    def crossover(self, embryo_id_1: str, embryo_id_2: str) -> str:
        """同策略交叉 — 交换基因组.

        从两个胚胎中各取部分基因组, 组合成新胚胎.
        "门当户对" — 同策略类型内交叉, 强化优势.

        Args:
            embryo_id_1: 第一个胚胎ID.
            embryo_id_2: 第二个胚胎ID.

        Returns:
            新胚胎ID.
        """
        registry = self._load_registry()
        row1 = registry.filter(pl.col("embryo_id") == embryo_id_1)
        row2 = registry.filter(pl.col("embryo_id") == embryo_id_2)

        if row1.is_empty() or row2.is_empty():
            raise ValueError("One or both embryos not found")

        gl1 = self._parse_genome_list(row1["genome_list"][0])
        gl2 = self._parse_genome_list(row2["genome_list"][0])

        # Combine and sample up to MAX_GENOMES
        combined = list(set(gl1 + gl2))
        if len(combined) > MAX_GENOMES:
            combined = random.sample(combined, MAX_GENOMES)
        combined = sorted(combined)

        # Ensure at least MIN_GENOMES
        if len(combined) < MIN_GENOMES:
            combined = sorted(list(set(gl1[:1] + gl2[:1])))

        n = len(combined)
        stage = {1: "single", 2: "pair", 3: "triple"}.get(n, "triple")

        # Average parent scores
        sv1 = float(row1["survival_score"][0]) if "survival_score" in row1.columns else 0.0
        pv1 = float(row1["performance_score"][0]) if "performance_score" in row1.columns else 0.0
        sv2 = float(row2["survival_score"][0]) if "survival_score" in row2.columns else 0.0
        pv2 = float(row2["performance_score"][0]) if "performance_score" in row2.columns else 0.0

        gen1 = int(row1["generation"][0]) if "generation" in row1.columns else 0
        gen2 = int(row2["generation"][0]) if "generation" in row2.columns else 0

        sv = (sv1 + sv2) / 2.0
        pv = (pv1 + pv2) / 2.0
        strategy = self._classify_strategy(sv, pv)

        new_id = self._generate_embryo_id()
        new_embryo = pl.DataFrame([{
            "embryo_id": new_id,
            "generation": max(gen1, gen2) + 1,
            "genome_list": combined,
            "stage": stage,
            "strategy_type": strategy,
            "survival_score": sv,
            "performance_score": pv,
            "fitness": (sv + pv) / 2.0,
            "status": "active",
            "birth_date": datetime.now().strftime("%Y-%m-%d"),
            "niche_hypothesis": "",
        }], schema=self._schema())

        self._append_to_registry(new_embryo)

        logger.info(
            f"Crossover: {embryo_id_1} × {embryo_id_2} → {new_id} "
            f"({combined})"
        )
        return new_id

    def hybridize(self, embryo_id_1: str, embryo_id_2: str) -> str:
        """跨策略杂交 — "物竞天择".

        不同策略类型的胚胎杂交, 创造新的可能性.
        Conservative × Aggressive 可能产生 Balanced,
        也可能产生 Asymmetric — 这正是进化的魅力.

        Args:
            embryo_id_1: 第一个胚胎ID.
            embryo_id_2: 第二个胚胎ID.

        Returns:
            新胚胎ID.
        """
        registry = self._load_registry()
        row1 = registry.filter(pl.col("embryo_id") == embryo_id_1)
        row2 = registry.filter(pl.col("embryo_id") == embryo_id_2)

        if row1.is_empty() or row2.is_empty():
            raise ValueError("One or both embryos not found")

        gl1 = self._parse_genome_list(row1["genome_list"][0])
        gl2 = self._parse_genome_list(row2["genome_list"][0])

        # Take one genome from each parent (asymmetric combination)
        g1 = random.choice(gl1)
        g2 = random.choice(gl2)

        if g1 == g2:
            # Same genome — try to add a third from the other parent
            others = [g for g in gl1 + gl2 if g != g1]
            if others:
                combined = sorted([g1, random.choice(others)])
            else:
                combined = [g1]
        else:
            combined = sorted([g1, g2])

        # Optionally add a third genome from the union
        if len(combined) < MAX_GENOMES and random.random() < 0.3:
            remaining = [g for g in list(set(gl1 + gl2)) if g not in combined]
            if remaining:
                combined.append(random.choice(remaining))
                combined = sorted(combined)

        n = len(combined)
        stage = {1: "single", 2: "pair", 3: "triple"}.get(n, "triple")

        # Weighted average: 60% from the better parent
        sv1 = float(row1["survival_score"][0]) if "survival_score" in row1.columns else 0.0
        pv1 = float(row1["performance_score"][0]) if "performance_score" in row1.columns else 0.0
        sv2 = float(row2["survival_score"][0]) if "survival_score" in row2.columns else 0.0
        pv2 = float(row2["performance_score"][0]) if "performance_score" in row2.columns else 0.0

        fit1 = (sv1 + pv1) / 2.0
        fit2 = (sv2 + pv2) / 2.0

        if fit1 >= fit2:
            sv = 0.6 * sv1 + 0.4 * sv2
            pv = 0.6 * pv1 + 0.4 * pv2
        else:
            sv = 0.4 * sv1 + 0.6 * sv2
            pv = 0.4 * pv1 + 0.6 * pv2

        strategy = self._classify_strategy(sv, pv)

        gen1 = int(row1["generation"][0]) if "generation" in row1.columns else 0
        gen2 = int(row2["generation"][0]) if "generation" in row2.columns else 0

        new_id = self._generate_embryo_id()
        new_embryo = pl.DataFrame([{
            "embryo_id": new_id,
            "generation": max(gen1, gen2) + 1,
            "genome_list": combined,
            "stage": stage,
            "strategy_type": strategy,
            "survival_score": sv,
            "performance_score": pv,
            "fitness": (sv + pv) / 2.0,
            "status": "active",
            "birth_date": datetime.now().strftime("%Y-%m-%d"),
            "niche_hypothesis": "",
        }], schema=self._schema())

        self._append_to_registry(new_embryo)

        s1 = str(row1["strategy_type"][0]) if "strategy_type" in row1.columns else "?"
        s2 = str(row2["strategy_type"][0]) if "strategy_type" in row2.columns else "?"
        logger.info(
            f"Hybridize: {embryo_id_1}({s1}) × {embryo_id_2}({s2}) → "
            f"{new_id}({strategy}) ({combined})"
        )
        return new_id

    # ------------------------------------------------------------------
    # Internal: Batch operations
    # ------------------------------------------------------------------

    def _batch_crossover(
        self, embryo_ids: list[str], candidate_df: pl.DataFrame
    ) -> list[str]:
        """批量同策略交叉.

        70%概率选择同策略伙伴, 30%概率选择任意伙伴.

        Args:
            embryo_ids: 参与交叉的胚胎ID列表.
            candidate_df: 候选胚胎DataFrame.

        Returns:
            新胚胎ID列表.
        """
        new_ids = []

        # Group by strategy type
        strategy_groups = {}
        for row in candidate_df.iter_rows(named=True):
            st = row.get("strategy_type", "Balanced")
            strategy_groups.setdefault(st, []).append(row["embryo_id"])

        all_ids = candidate_df.select("embryo_id").to_series().to_list()

        for eid in embryo_ids:
            # Find partner
            row = candidate_df.filter(pl.col("embryo_id") == eid)
            if row.is_empty():
                continue

            my_strategy = str(row["strategy_type"][0]) if "strategy_type" in row.columns else "Balanced"

            # 70% same strategy, 30% any
            if random.random() < _SAME_STRATEGY_RATIO:
                same_pool = [x for x in strategy_groups.get(my_strategy, []) if x != eid]
                if same_pool:
                    partner = random.choice(same_pool)
                else:
                    other_pool = [x for x in all_ids if x != eid]
                    if not other_pool:
                        continue
                    partner = random.choice(other_pool)
            else:
                other_pool = [x for x in all_ids if x != eid]
                if not other_pool:
                    continue
                partner = random.choice(other_pool)

            try:
                new_id = self.crossover(eid, partner)
                new_ids.append(new_id)
            except ValueError:
                continue

        return new_ids

    def _batch_hybridize(
        self, embryo_ids: list[str], candidate_df: pl.DataFrame
    ) -> list[str]:
        """批量跨策略杂交.

        故意选择不同策略类型的胚胎进行杂交.

        Args:
            embryo_ids: 参与杂交的胚胎ID列表.
            candidate_df: 候选胚胎DataFrame.

        Returns:
            新胚胎ID列表.
        """
        new_ids = []

        # Group by strategy type
        strategy_groups = {}
        for row in candidate_df.iter_rows(named=True):
            st = row.get("strategy_type", "Balanced")
            strategy_groups.setdefault(st, []).append(row["embryo_id"])

        strategies = list(strategy_groups.keys())
        all_ids = candidate_df.select("embryo_id").to_series().to_list()

        for eid in embryo_ids:
            row = candidate_df.filter(pl.col("embryo_id") == eid)
            if row.is_empty():
                continue

            my_strategy = str(row["strategy_type"][0]) if "strategy_type" in row.columns else "Balanced"

            # Try to find a different-strategy partner
            other_strategies = [s for s in strategies if s != my_strategy]
            partner = None

            if other_strategies:
                # 70% pick from different strategy
                if random.random() < _SAME_STRATEGY_RATIO:
                    target_strategy = random.choice(other_strategies)
                    pool = strategy_groups.get(target_strategy, [])
                    if pool:
                        partner = random.choice(pool)

            # Fallback: any embryo
            if partner is None:
                other_pool = [x for x in all_ids if x != eid]
                if other_pool:
                    partner = random.choice(other_pool)

            if partner is None:
                continue

            try:
                new_id = self.hybridize(eid, partner)
                new_ids.append(new_id)
            except ValueError:
                continue

        return new_ids

    # ------------------------------------------------------------------
    # Internal: Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _schema() -> dict:
        """Embryo注册表Schema."""
        return {
            "embryo_id": pl.Utf8,
            "generation": pl.Int32,
            "genome_list": pl.List(pl.Utf8),
            "stage": pl.Utf8,
            "strategy_type": pl.Utf8,
            "survival_score": pl.Float64,
            "performance_score": pl.Float64,
            "fitness": pl.Float64,
            "status": pl.Utf8,
            "birth_date": pl.Utf8,
            "niche_hypothesis": pl.Utf8,
        }

    @staticmethod
    def _classify_strategy(sv: float, pv: float) -> str:
        """分类策略类型 (与generator/evaluator一致)."""
        if sv >= _SV_CONSERVATIVE:
            return "Conservative"
        if pv >= _PV_AGGRESSIVE:
            return "Aggressive"
        if abs(sv - pv) < _SV_PV_BALANCED_GAP:
            return "Balanced"
        return "Asymmetric"

    @staticmethod
    def _parse_genome_list(genome_list) -> list[str]:
        """解析genome_list字段 (兼容List和String格式)."""
        if isinstance(genome_list, list):
            return list(genome_list)
        if isinstance(genome_list, str):
            return [g.strip() for g in genome_list.strip("[]").split(",") if g.strip()]
        return []

    @staticmethod
    def _load_registry() -> pl.DataFrame:
        """加载胚胎注册表."""
        path = PathGuard.get_embryo_path("embryo_registry.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame()

    @staticmethod
    def _load_genome_pool() -> pl.DataFrame:
        """加载Genome Pool."""
        path = PathGuard.get_genome_path("genome_registry.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame()

    def _generate_embryo_id(self) -> str:
        """生成唯一的胚胎ID (E000001格式)."""
        registry = self._load_registry()
        if registry.is_empty() or "embryo_id" not in registry.columns:
            return "E000001"

        existing_ids = registry.select("embryo_id").to_series().to_list()
        max_num = 0
        for eid in existing_ids:
            if eid.startswith("E") and eid[1:].isdigit():
                num = int(eid[1:])
                if num > max_num:
                    max_num = num

        return f"E{max_num + 1:06d}"

    def _append_to_registry(self, new_embryo: pl.DataFrame) -> None:
        """将新胚胎追加到注册表."""
        registry = self._load_registry()

        if registry.is_empty():
            updated = new_embryo
        else:
            updated = pl.concat([registry, new_embryo], how="diagonal_relaxed")

        path = PathGuard.get_embryo_path("embryo_registry.parquet")
        PathGuard.write_parquet(updated, path)
