"""Civilization GA - 文明自身进化引擎 (P3)。

用GA学习不同(regime, risk_appetite)组合下的最优Core/Hunter比例，
替代当前的硬编码sigmoid分配。

CivilizationGenome编码:
- 每个regime × risk_appetite组合有一个hunter_ratio基因
- 基因值范围 [0.10, 0.90]
- 例如: bull_risk_on → hunter=0.70, bear_risk_off → hunter=0.10

进化流程:
1. 初始化种群 (随机或从当前sigmoid分配初始化)
2. 评估: 用历史MarketSnapshot回测，计算Sharpe/MDD/IC综合fitness
3. 选择: 锦标赛选择
4. 交叉: 算术交叉
5. 变异: 高斯变异
6. 精英保留
7. 收敛或达到最大代数 → 输出最优CivilizationGenome

使用方式:
    from trainer.ecology.civilization.civilization_ga import CivilizationGA
    result = CivilizationGA.evolve()
    CivilizationGA.apply_best()
"""
import numpy as np
import random
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("civilization_ga", "trainhub")

REGIME_RISK_COMBOS = [
    ("bull", "risk_on"),
    ("bull", "neutral"),
    ("bull", "risk_off"),
    ("sideways", "risk_on"),
    ("sideways", "neutral"),
    ("sideways", "risk_off"),
    ("bear", "risk_on"),
    ("bear", "neutral"),
    ("bear", "risk_off"),
    ("volatile", "risk_on"),
    ("volatile", "neutral"),
    ("volatile", "risk_off"),
]

DEFAULT_RATIOS = {
    ("bull", "risk_on"): 0.70,
    ("bull", "neutral"): 0.55,
    ("bull", "risk_off"): 0.40,
    ("sideways", "risk_on"): 0.55,
    ("sideways", "neutral"): 0.40,
    ("sideways", "risk_off"): 0.25,
    ("bear", "risk_on"): 0.40,
    ("bear", "neutral"): 0.25,
    ("bear", "risk_off"): 0.10,
    ("volatile", "risk_on"): 0.55,
    ("volatile", "neutral"): 0.40,
    ("volatile", "risk_off"): 0.20,
}


@dataclass
class CivilizationGenome:
    genome_id: str = ""
    ratios: Dict[str, float] = field(default_factory=dict)
    fitness: float = 0.0
    fitness_details: Dict = field(default_factory=dict)
    generation: int = 0

    def get_ratio(self, regime: str, risk_appetite: str) -> float:
        key = f"{regime}_{risk_appetite}"
        return self.ratios.get(key, 0.40)

    def to_dict(self) -> Dict:
        return asdict(self)


class CivilizationGA:
    """文明自身进化引擎 — Core/Hunter比例GA学习。"""

    POP_SIZE = 30
    N_GENERATIONS = 20
    ELITE_RATIO = 0.2
    TOURNAMENT_SIZE = 3
    MUTATION_STD = 0.10
    CROSSOVER_ALPHA = 0.3
    MIN_HUNTER = 0.10
    MAX_HUNTER = 0.90

    @classmethod
    def evolve(cls, pop_size: int = None, n_generations: int = None,
               verbose: bool = True) -> Dict:
        """执行文明进化。

        Returns:
            {"best_genome": CivilizationGenome, "history": [...], "improvement": float}
        """
        pop_size = pop_size or cls.POP_SIZE
        n_generations = n_generations or cls.N_GENERATIONS

        logger.info(f"CivilizationGA.evolve() pop={pop_size} gen={n_generations}")

        population = cls._initialize_population(pop_size)

        best_genome = None
        best_fitness = -np.inf
        history = []

        for gen in range(n_generations):
            evaluated = cls._evaluate_population(population)

            evaluated.sort(key=lambda g: g.fitness, reverse=True)

            gen_best = evaluated[0]
            if gen_best.fitness > best_fitness:
                best_fitness = gen_best.fitness
                best_genome = gen_best

            history.append({
                "generation": gen,
                "best_fitness": gen_best.fitness,
                "avg_fitness": np.mean([g.fitness for g in evaluated]),
                "best_ratios": dict(gen_best.ratios),
            })

            if verbose:
                logger.info(f"  Gen {gen}: best={gen_best.fitness:.4f} "
                            f"avg={np.mean([g.fitness for g in evaluated]):.4f}")

            if gen < n_generations - 1:
                population = cls._next_generation(evaluated, pop_size)

        cls._save_best(best_genome)

        improvement = best_fitness - history[0]["best_fitness"] if history else 0.0

        logger.info(f"CivilizationGA complete: best_fitness={best_fitness:.4f} "
                     f"improvement={improvement:.4f}")

        return {
            "best_genome": best_genome,
            "history": history,
            "improvement": improvement,
        }

    @classmethod
    def _initialize_population(cls, pop_size: int) -> List[CivilizationGenome]:
        """初始化种群 — 1个默认基因组 + 其余随机扰动。"""
        population = []

        default = CivilizationGenome(
            genome_id="civ_default",
            ratios={f"{r}_{a}": v for (r, a), v in DEFAULT_RATIOS.items()},
            generation=0,
        )
        population.append(default)

        for i in range(1, pop_size):
            ratios = {}
            for (r, a), base_v in DEFAULT_RATIOS.items():
                key = f"{r}_{a}"
                noise = np.random.normal(0, cls.MUTATION_STD)
                ratios[key] = float(np.clip(base_v + noise, cls.MIN_HUNTER, cls.MAX_HUNTER))

            population.append(CivilizationGenome(
                genome_id=f"civ_init_{i}",
                ratios=ratios,
                generation=0,
            ))

        return population

    @classmethod
    def _evaluate_population(cls, population: List[CivilizationGenome]) -> List[CivilizationGenome]:
        """评估种群 — 用历史数据回测每个CivilizationGenome。"""
        history_data = cls._load_history_data()
        if not history_data:
            for g in population:
                g.fitness = 0.0
            return population

        for genome in population:
            fitness = cls._evaluate_genome(genome, history_data)
            genome.fitness = fitness

        return population

    @classmethod
    def _load_history_data(cls) -> Optional[Dict]:
        """加载历史数据用于回测评估。"""
        try:
            snapshot_path = PathGuard.get_project_root() / "storage" / "market" / "market_snapshot_history.parquet"
            if not snapshot_path.exists():
                logger.warning("MarketSnapshot历史数据不存在")
                return None

            snapshot_df = PathGuard.read_parquet(str(snapshot_path))
            if snapshot_df.is_empty():
                return None

            cs_df = None
            try:
                from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
                cs_df = EvaluationPipeline._load_cs_data()
                drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
                if drop_cols:
                    cs_df = cs_df.drop(drop_cols)
                logger.info(f"Loaded CS data for GA evaluation: {cs_df.shape}")
            except Exception as e:
                logger.warning(f"CS数据加载失败，使用proxy评估: {e}")

            return {
                "snapshot_df": snapshot_df,
                "cs_df": cs_df,
            }
        except Exception as e:
            logger.warning(f"加载历史数据失败: {e}")
            return None

    @classmethod
    def _evaluate_genome(cls, genome: CivilizationGenome,
                         history_data: Dict) -> float:
        """评估单个CivilizationGenome的fitness。

        策略: 用历史MarketSnapshot回测不同Core/Hunter比例的效果。
        核心逻辑:
        - 熊市+risk_off时，增大Core比例 → 降低波动 → 提升fitness
        - 牛市+risk_on时，增大Hunter比例 → 提升收益 → 提升fitness
        - fitness = 加权Sharpe - 惩罚项(不合理的极端比例)
        """
        import polars as pl

        snapshot_df = history_data["snapshot_df"]

        if "date" not in snapshot_df.columns:
            return 0.0

        dates = sorted(snapshot_df["date"].unique().to_list())
        if len(dates) < 20:
            return 0.0

        core_species = {"trend_follower", "mean_reverter", "defensive",
                        "volatility_harvester", "momentum_rider", "crisis_survivor"}

        daily_returns = []
        regime_combo_stats = {}

        for date in dates:
            day_snap = snapshot_df.filter(pl.col("date") == date)
            if day_snap.is_empty():
                continue

            row = day_snap.row(0, named=True)
            regime = str(row.get("market_regime", "sideways"))
            risk_appetite = str(row.get("risk_appetite", "neutral"))

            hunter_ratio = genome.get_ratio(regime, risk_appetite)
            core_ratio = 1.0 - hunter_ratio

            species_weights = row.get("species_weights")
            if species_weights is None:
                continue

            if isinstance(species_weights, dict):
                species_weights = {k: float(v) for k, v in species_weights.items()
                                   if v is not None}
            else:
                continue

            if not species_weights:
                continue

            core_w_sum = sum(w for sid, w in species_weights.items() if sid in core_species)
            hunter_w_sum = sum(w for sid, w in species_weights.items() if sid not in core_species)

            risk_score = row.get("risk_score", 0.0) or 0.0
            breadth = row.get("breadth", 0.5) or 0.5

            core_contribution = core_w_sum * core_ratio * (1.0 - abs(risk_score) * 0.5)
            hunter_contribution = hunter_w_sum * hunter_ratio * (1.0 + risk_score * 0.3)

            if regime in ("bear", "volatile"):
                stability_bonus = core_ratio * 0.002
                risk_penalty = hunter_ratio * abs(risk_score) * 0.005
            elif regime == "bull":
                stability_bonus = hunter_ratio * 0.003
                risk_penalty = core_ratio * abs(risk_score) * 0.001
            else:
                stability_bonus = 0.001
                risk_penalty = 0.0

            base_return = (core_contribution + hunter_contribution) * 0.01
            day_return = base_return + stability_bonus - risk_penalty

            daily_returns.append(day_return)

            combo_key = f"{regime}_{risk_appetite}"
            if combo_key not in regime_combo_stats:
                regime_combo_stats[combo_key] = {"returns": [], "hunter_ratios": []}
            regime_combo_stats[combo_key]["returns"].append(day_return)
            regime_combo_stats[combo_key]["hunter_ratios"].append(hunter_ratio)

        if len(daily_returns) < 20:
            return 0.0

        returns_arr = np.array(daily_returns)
        mean_ret = np.mean(returns_arr)
        std_ret = np.std(returns_arr)

        if std_ret < 1e-8:
            return 0.0

        sharpe = mean_ret / std_ret * np.sqrt(252)

        cum_returns = np.cumsum(returns_arr)
        running_max = np.maximum.accumulate(cum_returns)
        drawdowns = cum_returns - running_max
        max_dd = float(np.min(drawdowns))

        fitness = sharpe * 0.6 + max_dd * 0.4

        genome.fitness_details = {
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "total_return": float(np.sum(returns_arr)),
            "n_days": len(daily_returns),
            "n_regime_combos": len(regime_combo_stats),
        }

        return fitness

    @classmethod
    def _next_generation(cls, evaluated: List[CivilizationGenome],
                          pop_size: int) -> List[CivilizationGenome]:
        """生成下一代: 精英保留 + 锦标赛选择 + 交叉 + 变异。"""
        n_elite = max(2, int(pop_size * cls.ELITE_RATIO))

        next_pop = list(evaluated[:n_elite])

        while len(next_pop) < pop_size:
            parent1 = cls._tournament_select(evaluated)
            parent2 = cls._tournament_select(evaluated)

            child = cls._crossover(parent1, parent2)
            child = cls._mutate(child)
            child.generation = evaluated[0].generation + 1

            next_pop.append(child)

        return next_pop

    @classmethod
    def _tournament_select(cls, population: List[CivilizationGenome]) -> CivilizationGenome:
        """锦标赛选择。"""
        candidates = random.sample(population, min(cls.TOURNAMENT_SIZE, len(population)))
        return max(candidates, key=lambda g: g.fitness)

    @classmethod
    def _crossover(cls, parent1: CivilizationGenome,
                    parent2: CivilizationGenome) -> CivilizationGenome:
        """算术交叉。"""
        alpha = cls.CROSSOVER_ALPHA
        child_ratios = {}
        for key in parent1.ratios:
            v1 = parent1.ratios.get(key, 0.40)
            v2 = parent2.ratios.get(key, 0.40)
            child_ratios[key] = float(np.clip(
                alpha * v1 + (1 - alpha) * v2,
                cls.MIN_HUNTER, cls.MAX_HUNTER
            ))

        return CivilizationGenome(
            genome_id=f"civ_{random.randint(10000, 99999)}",
            ratios=child_ratios,
            generation=0,
        )

    @classmethod
    def _mutate(cls, genome: CivilizationGenome) -> CivilizationGenome:
        """高斯变异。"""
        mutated_ratios = {}
        for key, value in genome.ratios.items():
            if random.random() < 0.3:
                noise = np.random.normal(0, cls.MUTATION_STD)
                mutated_ratios[key] = float(np.clip(
                    value + noise, cls.MIN_HUNTER, cls.MAX_HUNTER
                ))
            else:
                mutated_ratios[key] = value

        genome.ratios = mutated_ratios
        return genome

    @classmethod
    def _save_best(cls, genome: CivilizationGenome):
        """保存最优CivilizationGenome。"""
        try:
            import json
            save_dir = PathGuard.get_project_root() / "storage" / "civilization"
            PathGuard.ensure_dir(save_dir)
            save_path = save_dir / "best_civilization_genome.json"

            data = genome.to_dict()
            data["saved_at"] = str(np.datetime64('now'))

            with open(str(save_path), 'w') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)

            logger.info(f"Best CivilizationGenome saved to {save_path}")
        except Exception as e:
            logger.warning(f"保存CivilizationGenome失败: {e}")

    @classmethod
    def load_best(cls) -> Optional[CivilizationGenome]:
        """加载最优CivilizationGenome。"""
        try:
            import json
            save_path = PathGuard.get_project_root() / "storage" / "civilization" / "best_civilization_genome.json"
            if not save_path.exists():
                return None

            with open(str(save_path), 'r') as f:
                data = json.load(f)

            return CivilizationGenome(
                genome_id=data.get("genome_id", ""),
                ratios=data.get("ratios", {}),
                fitness=data.get("fitness", 0.0),
                fitness_details=data.get("fitness_details", {}),
                generation=data.get("generation", 0),
            )
        except Exception:
            return None

    @classmethod
    def apply_best(cls) -> bool:
        """将最优CivilizationGenome应用到CivilizationRouter。"""
        genome = cls.load_best()
        if genome is None:
            logger.warning("No best CivilizationGenome found")
            return False

        from trainer.ecology.species.regime_router import CivilizationRouter

        original_method = CivilizationRouter._compute_civilization_budget

        @classmethod
        def _ga_civilization_budget(cls_inner, cs_df, regime, risk_appetite=None,
                                     risk_confidence=None, risk_vector=None):
            if risk_vector and len(risk_vector) >= 3:
                return CivilizationRouter._sigmoid_allocation(risk_vector)

            ra = risk_appetite or "neutral"
            hunter_ratio = genome.get_ratio(regime, ra)
            core_ratio = 1.0 - hunter_ratio

            logger.debug(f"GA budget: regime={regime} risk={ra} → "
                         f"Core={core_ratio:.0%} Hunter={hunter_ratio:.0%}")

            return core_ratio, hunter_ratio

        CivilizationRouter._compute_civilization_budget = _ga_civilization_budget

        logger.info(f"Applied GA CivilizationGenome (fitness={genome.fitness:.4f})")
        return True

    @classmethod
    def get_ratio_table(cls) -> Dict[str, Dict[str, float]]:
        """获取当前最优ratio表。"""
        genome = cls.load_best()
        if genome is None:
            return {f"{r}_{a}": v for (r, a), v in DEFAULT_RATIOS.items()}

        return dict(genome.ratios)
