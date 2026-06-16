"""
Embryo Generator - ACOS 2.1-6 胚胎生成器

Embryo = Genome协同行为实验 (NOT random combination)
Embryogenesis stages: Single → Pair → Triple (禁止4+)
MIN_GENOMES = 1, MAX_GENOMES = 3

"物竞天择，不是门当户对" — any genome can combine with any other

Schema:
  embryo_id: E000001 format
  generation: generation number
  genome_list: list of genome_ids (1-3)
  stage: single/pair/triple
  strategy_type: Conservative/Aggressive/Balanced/Asymmetric
  survival_score: SV average
  performance_score: PV average
  fitness: overall fitness
  status: active/dead/dormant
  birth_date: creation date
  niche_hypothesis: hypothesized niche
"""
from __future__ import annotations

import random
from datetime import datetime
from itertools import combinations
from typing import Optional

import polars as pl

from core.execution_guard import ExecutionGuard
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("embryo_generator", "trainhub")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_GENOMES = 1
MAX_GENOMES = 3

# Strategy classification thresholds
_SV_CONSERVATIVE = 0.8
_PV_AGGRESSIVE = 0.8
_SV_PV_BALANCED_GAP = 0.15

# Embryogenesis stage caps
_MAX_SINGLE_EMBRYOS = 500
_MAX_PAIR_EMBRYOS = 300
_MAX_TRIPLE_EMBRYOS = 150

# Top-K singles/pairs to promote to next stage
_TOP_K_SINGLES = 200
_TOP_K_PAIRS = 100


class EmbryoGenerator:
    """ACOS 2.1-6 胚胎生成器

    三阶段胚胎发生:
      Stage 1 (Single): 每个Genome作为独立胚胎
      Stage 2 (Pair):   Top Single两两组合
      Stage 3 (Triple): Top Pair扩展第三个Genome

    禁止4+组合 — 边际递减, 复杂度爆炸
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        genome_pool: Optional[pl.DataFrame] = None,
        n_embryos: int = 500,
    ) -> pl.DataFrame:
        """生成胚胎, 三阶段胚胎发生管线.

        Args:
            genome_pool: Genome注册表DataFrame, 需含 genome_id, fitness_score 列.
                为None时从 storage/genome/ 加载.
            n_embryos: 目标胚胎总数 (大致).

        Returns:
            胚胎注册表 DataFrame.
        """
        with ExecutionGuard.enter("embryo_generator"):
            logger.info("=" * 60)
            logger.info("Embryo Generator - ACOS 2.1-6")
            logger.info("=" * 60)

            if genome_pool is None:
                genome_pool = self._load_genome_pool()

            if is_empty(genome_pool):
                logger.error("No genome pool available for embryo generation")
                return pl.DataFrame(schema=self._schema())

            genome_ids = genome_pool.select("genome_id").to_series().to_list()
            logger.info(f"Genome pool: {len(genome_ids)} genomes")

            # Stage 1: Single embryos
            singles = self.generate_single_embryos(genome_pool)
            logger.info(f"Stage 1 (Single): {singles.height} embryos")

            # Stage 2: Pair embryos from top singles
            top_singles = singles.sort("fitness", descending=True).head(
                min(_TOP_K_SINGLES, singles.height)
            )
            pairs = self.generate_pair_embryos(top_singles)
            logger.info(f"Stage 2 (Pair): {pairs.height} embryos")

            # Stage 3: Triple embryos from top pairs
            top_pairs = pairs.sort("fitness", descending=True).head(
                min(_TOP_K_PAIRS, pairs.height)
            )
            triples = self.generate_triple_embryos(top_pairs)
            logger.info(f"Stage 3 (Triple): {triples.height} embryos")

            # Merge all stages
            all_embryos = pl.concat(
                [singles, pairs, triples], how="diagonal_relaxed"
            )

            # Trim to target count if exceeded
            if all_embryos.height > n_embryos:
                all_embryos = all_embryos.sort("fitness", descending=True).head(
                    n_embryos
                )

            # Assign sequential embryo_id
            all_embryos = self._assign_embryo_ids(all_embryos)

            # Save
            self.save(all_embryos)

            logger.info(f"Embryo generation complete: {all_embryos.height} embryos")
            return all_embryos

    def generate_single_embryos(self, genome_pool: pl.DataFrame) -> pl.DataFrame:
        """Stage 1: 每个Genome作为独立胚胎.

        每个genome单独成为1个embryo, 测试其独立预测能力.
        这是自然选择的起点 — 只有足够好的基因才值得组合.

        Args:
            genome_pool: Genome注册表, 需含 genome_id, fitness_score 列.

        Returns:
            Single stage 胚胎 DataFrame.
        """
        genome_ids = genome_pool.select("genome_id").to_series().to_list()

        # Get fitness scores if available for initial ranking
        fitness_col = "fitness_score" if "fitness_score" in genome_pool.columns else None

        rows = []
        for gid in genome_ids[:_MAX_SINGLE_EMBRYOS]:
            # Get genome fitness as initial embryo fitness proxy
            if fitness_col:
                fit_val = genome_pool.filter(
                    pl.col("genome_id") == gid
                ).select(fitness_col).item() or 0.0
            else:
                fit_val = 0.0

            # Get SV/PV from genome pool if available
            sv = self._get_genome_score(genome_pool, gid, "survival_score")
            pv = self._get_genome_score(genome_pool, gid, "performance_score")

            strategy = self.classify_strategy(sv, pv)

            rows.append({
                "genome_list": [gid],
                "stage": "single",
                "strategy_type": strategy,
                "survival_score": sv,
                "performance_score": pv,
                "fitness": fit_val,
                "status": "active",
                "birth_date": datetime.now().strftime("%Y-%m-%d"),
                "generation": 0,
                "niche_hypothesis": "",
            })

        if not rows:
            return pl.DataFrame(schema=self._schema())

        return pl.DataFrame(rows, schema=self._schema())

    def generate_pair_embryos(self, top_singles: pl.DataFrame) -> pl.DataFrame:
        """Stage 2: 从Top Single胚胎两两组合.

        "物竞天择，不是门当户对" — 任何genome可以与任何其他genome组合.
        不限制strategy_type必须相同.

        Args:
            top_singles: Top Single胚胎 DataFrame.

        Returns:
            Pair stage 胚胎 DataFrame.
        """
        if top_singles.height < 2:
            logger.warning("Not enough single embryos for pair generation")
            return pl.DataFrame(schema=self._schema())

        # Extract genome_ids from single embryos
        single_genomes = []
        for row in top_singles.iter_rows(named=True):
            gl = row["genome_list"]
            if isinstance(gl, str):
                gl = [g.strip() for g in gl.strip("[]").split(",") if g.strip()]
            if gl:
                single_genomes.append(gl[0])

        # Enumerate all pairs
        pair_candidates = list(combinations(range(len(single_genomes)), 2))

        # Cap the number of pairs
        if len(pair_candidates) > _MAX_PAIR_EMBRYOS:
            pair_candidates = random.sample(pair_candidates, _MAX_PAIR_EMBRYOS)

        # Build genome_id → (sv, pv) lookup from top_singles
        sv_map = {}
        pv_map = {}
        for row in top_singles.iter_rows(named=True):
            gl = row["genome_list"]
            if isinstance(gl, str):
                gl = [g.strip() for g in gl.strip("[]").split(",") if g.strip()]
            if gl:
                gid = gl[0]
                sv_map[gid] = row.get("survival_score", 0.0) or 0.0
                pv_map[gid] = row.get("performance_score", 0.0) or 0.0

        rows = []
        for i, j in pair_candidates:
            g1, g2 = single_genomes[i], single_genomes[j]
            genome_list = sorted([g1, g2])

            # SV/PV = average of component genomes
            sv = (sv_map.get(g1, 0.0) + sv_map.get(g2, 0.0)) / 2.0
            pv = (pv_map.get(g1, 0.0) + pv_map.get(g2, 0.0)) / 2.0

            strategy = self.classify_strategy(sv, pv)
            fitness = (sv + pv) / 2.0

            # Niche hypothesis: infer from strategy
            niche = self._infer_niche_hypothesis(strategy, genome_list)

            rows.append({
                "genome_list": genome_list,
                "stage": "pair",
                "strategy_type": strategy,
                "survival_score": sv,
                "performance_score": pv,
                "fitness": fitness,
                "status": "active",
                "birth_date": datetime.now().strftime("%Y-%m-%d"),
                "generation": 0,
                "niche_hypothesis": niche,
            })

        if not rows:
            return pl.DataFrame(schema=self._schema())

        return pl.DataFrame(rows, schema=self._schema())

    def generate_triple_embryos(self, top_pairs: pl.DataFrame) -> pl.DataFrame:
        """Stage 3: 从Top Pair胚胎扩展第三个Genome.

        从Top Pair中, 为每对添加一个新Genome形成三元组.
        禁止4+组合 — 边际递减, 复杂度爆炸.

        Args:
            top_pairs: Top Pair胚胎 DataFrame.

        Returns:
            Triple stage 胚胎 DataFrame.
        """
        if top_pairs.height < 1:
            logger.warning("Not enough pair embryos for triple generation")
            return pl.DataFrame(schema=self._schema())

        # Load full genome pool for third genome candidates
        genome_pool = self._load_genome_pool()
        if is_empty(genome_pool):
            return pl.DataFrame(schema=self._schema())

        all_genome_ids = genome_pool.select("genome_id").to_series().to_list()

        # Build genome score lookup
        sv_map = {}
        pv_map = {}
        if "survival_score" in genome_pool.columns:
            for row in genome_pool.iter_rows(named=True):
                sv_map[row["genome_id"]] = row.get("survival_score", 0.0) or 0.0
                pv_map[row["genome_id"]] = row.get("performance_score", 0.0) or 0.0

        # Also populate from pair data
        for row in top_pairs.iter_rows(named=True):
            gl = row["genome_list"]
            if isinstance(gl, str):
                gl = [g.strip() for g in gl.strip("[]").split(",") if g.strip()]
            for gid in gl:
                if gid not in sv_map:
                    sv_map[gid] = row.get("survival_score", 0.0) or 0.0
                    pv_map[gid] = row.get("performance_score", 0.0) or 0.0

        rows = []
        seen_signatures = set()

        for row in top_pairs.iter_rows(named=True):
            gl = row["genome_list"]
            if isinstance(gl, str):
                gl = [g.strip() for g in gl.strip("[]").split(",") if g.strip()]

            if len(gl) != 2:
                continue

            pair_sv = row.get("survival_score", 0.0) or 0.0
            pair_pv = row.get("performance_score", 0.0) or 0.0

            # Sample candidate third genomes
            candidates = [g for g in all_genome_ids if g not in gl]
            if not candidates:
                continue

            # Sample up to 5 candidates per pair
            n_sample = min(5, len(candidates))
            sampled = random.sample(candidates, n_sample)

            for third in sampled:
                triple = sorted(gl + [third])
                sig = "+".join(triple)
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)

                sv = (pair_sv * 2 + sv_map.get(third, 0.0)) / 3.0
                pv = (pair_pv * 2 + pv_map.get(third, 0.0)) / 3.0

                strategy = self.classify_strategy(sv, pv)
                fitness = (sv + pv) / 2.0
                niche = self._infer_niche_hypothesis(strategy, triple)

                rows.append({
                    "genome_list": triple,
                    "stage": "triple",
                    "strategy_type": strategy,
                    "survival_score": sv,
                    "performance_score": pv,
                    "fitness": fitness,
                    "status": "active",
                    "birth_date": datetime.now().strftime("%Y-%m-%d"),
                    "generation": 0,
                    "niche_hypothesis": niche,
                })

                if len(rows) >= _MAX_TRIPLE_EMBRYOS:
                    break

            if len(rows) >= _MAX_TRIPLE_EMBRYOS:
                break

        if not rows:
            return pl.DataFrame(schema=self._schema())

        return pl.DataFrame(rows, schema=self._schema())

    @staticmethod
    def classify_strategy(sv_avg: float, pv_avg: float) -> str:
        """根据SV/PV均值分类策略类型.

        - Conservative: SV >= 0.8 (高生存, 稳健)
        - Aggressive:   PV >= 0.8 (高收益, 激进)
        - Balanced:     |SV - PV| < 0.15 (均衡)
        - Asymmetric:   其他 (非对称)

        Args:
            sv_avg: Survival Value 平均值.
            pv_avg: Performance Value 平均值.

        Returns:
            策略类型字符串.
        """
        if sv_avg >= _SV_CONSERVATIVE:
            return "Conservative"
        if pv_avg >= _PV_AGGRESSIVE:
            return "Aggressive"
        if abs(sv_avg - pv_avg) < _SV_PV_BALANCED_GAP:
            return "Balanced"
        return "Asymmetric"

    def save(self, embryo_df: pl.DataFrame) -> None:
        """保存胚胎注册表.

        Args:
            embryo_df: 胚胎 DataFrame.
        """
        path = PathGuard.get_embryo_path("embryo_registry.parquet")
        PathGuard.write_parquet(embryo_df, path)
        logger.info(f"Saved {embryo_df.height} embryos to {path}")

    def load(self) -> pl.DataFrame:
        """加载胚胎注册表.

        Returns:
            胚胎 DataFrame, 文件不存在时返回空 DataFrame.
        """
        path = PathGuard.get_embryo_path("embryo_registry.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame(schema=self._schema())

    def stats(self) -> dict:
        """返回胚胎统计信息.

        Returns:
            包含各维度分布的统计字典.
        """
        embryo_df = self.load()
        if embryo_df.is_empty():
            return {
                "total": 0,
                "by_stage": {},
                "by_strategy": {},
                "by_status": {},
                "avg_fitness": 0.0,
                "avg_sv": 0.0,
                "avg_pv": 0.0,
            }

        by_stage = (
            embryo_df.group_by("stage")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )
        by_strategy = (
            embryo_df.group_by("strategy_type")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )
        by_status = (
            embryo_df.group_by("status")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )

        return {
            "total": embryo_df.height,
            "by_stage": dict(zip(by_stage["stage"], by_stage["count"])),
            "by_strategy": dict(zip(by_strategy["strategy_type"], by_strategy["count"])),
            "by_status": dict(zip(by_status["status"], by_status["count"])),
            "avg_fitness": float(embryo_df.select(pl.col("fitness").mean()).item() or 0),
            "avg_sv": float(embryo_df.select(pl.col("survival_score").mean()).item() or 0),
            "avg_pv": float(embryo_df.select(pl.col("performance_score").mean()).item() or 0),
        }

    # ------------------------------------------------------------------
    # Internal helpers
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
    def _assign_embryo_ids(df: pl.DataFrame) -> pl.DataFrame:
        """分配 embryo_id (E000001 格式)."""
        ids = [f"E{i + 1:06d}" for i in range(df.height)]
        return df.with_columns(pl.Series("embryo_id", ids, dtype=pl.Utf8))

    @staticmethod
    def _load_genome_pool() -> pl.DataFrame:
        """加载Genome Pool."""
        path = PathGuard.get_genome_path("genome_registry.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        logger.warning(f"Genome registry not found at {path}")
        return pl.DataFrame()

    @staticmethod
    def _get_genome_score(
        genome_pool: pl.DataFrame, genome_id: str, score_col: str
    ) -> float:
        """从Genome Pool获取指定genome的分数."""
        if score_col not in genome_pool.columns:
            return 0.0
        result = genome_pool.filter(pl.col("genome_id") == genome_id).select(score_col)
        if result.height == 0:
            return 0.0
        val = result.item()
        return float(val) if val is not None else 0.0

    @staticmethod
    def _infer_niche_hypothesis(strategy: str, genome_list: list[str]) -> str:
        """从策略类型和基因组推断生态位假设."""
        n = len(genome_list)
        if strategy == "Conservative":
            return f"low_volatility_{n}gen"
        if strategy == "Aggressive":
            return f"high_momentum_{n}gen"
        if strategy == "Balanced":
            return f"all_weather_{n}gen"
        # Asymmetric
        return f"regime_adaptive_{n}gen"


def is_empty(df: pl.DataFrame) -> bool:
    """Check if a DataFrame is empty or None."""
    return df is None or df.is_empty()
