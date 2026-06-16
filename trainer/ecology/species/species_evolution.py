"""Species Evolution - 物种级演化调度器。

支持分物种/分regime进化:
- 物种专属进化参数 (pop_size/generations/early_stop)
- 自适应早停 (stagnation > patience → 终止)
- 灭绝/重生 (extinct → rebirth → 重新进化)
- Alpha年龄衰减 (max_age_days → 降权)
- 结果保存到物种库而非全局champion
- 物种并行进化 (spawn模式, N_WORKERS=4)
"""
import polars as pl
import random
import multiprocessing
from typing import Dict, List, Optional
from trainer.ecology.evolution.genome.schema import (
    Genome, FactorGenome, FactorGene, CSGenome, PortfolioGenome,
    EcologyGenome, RegimeAwareGenome, DynamicWindowGenome,
)
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.evolution.genome.validator import GenomeValidator
from trainer.ecology.evolution.population.initialize import PopulationInitializer, DEFAULT_FACTOR_PARAMS
from trainer.ecology.evolution.crossover.orthogonal import OrthogonalCrossover
from trainer.ecology.evolution.mutation.adaptive import AdaptiveMutator
from trainer.ecology.evolution.selection.tournament import TournamentSelection
from trainer.ecology.evolution.selection.elitism import ElitismSelection
from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
from trainer.ecology.evolution.champion.shadow_validation import ShadowValidation
from trainer.ecology.species.species_config import SpeciesConfig, SPECIES_REGISTRY, get_core_species
from trainer.ecology.species.species_archive import SpeciesArchive
from trainer.ecology.stress.regime_map import RegimeMap
from core.logger import Logger

logger = Logger.get_logger("species_evolution", "trainhub")

N_WORKERS = 2


def _evolve_species_worker(species_id: str, config: Dict = None) -> Dict:
    """Top-level worker function for multiprocessing (spawn mode requires picklable)."""
    return SpeciesEvolution.run(species_id, config)


class SpeciesEvolution:
    """物种级演化调度器"""

    _regime_map_cache = {}

    @classmethod
    def run(cls, species_id: str, config: Dict = None,
            cs_df: 'pl.DataFrame' = None, label_df: 'pl.DataFrame' = None,
            regime_map=None) -> Dict:
        """运行物种级演化。

        Args:
            species_id: 物种ID (e.g., "trend_follower")
            config: 演化配置 (覆盖物种默认参数)
                - mode: "full" (默认) 或 "daily" (日常快速模式)
                - population_size: 种群大小
                - generations: 进化代数
                - early_stop_patience: 早停耐心

        Returns:
            演化结果摘要
        """
        if species_id not in SPECIES_REGISTRY:
            logger.error(f"Unknown species: {species_id}")
            return {"error": f"Unknown species: {species_id}"}

        species_cfg = SPECIES_REGISTRY[species_id]
        cfg = config or {}
        mode = cfg.get("mode", "full")

        seed = cfg.get("seed", None)
        if seed is not None:
            random.seed(seed)
            logger.info(f"  Random seed: {seed}")

        if mode == "daily":
            pop_size = cfg.get("population_size", species_cfg.daily_pop_size)
            n_generations = cfg.get("generations", species_cfg.daily_generations)
            early_stop_patience = cfg.get("early_stop_patience", species_cfg.daily_early_stop)
        else:
            pop_size = cfg.get("population_size", species_cfg.evo_pop_size)
            n_generations = cfg.get("generations", species_cfg.evo_generations)
            early_stop_patience = cfg.get("early_stop_patience", species_cfg.early_stop_patience)

        champion = SpeciesArchive.load_champion(species_id)
        if champion is not None and champion.fitness_details:
            champion_sharpe = champion.fitness_details.get("sharpe", 0.0)
            if SpeciesArchive.check_extinction(species_id, champion_sharpe):
                logger.info(f"Species [{species_id}] champion EXTINCT, triggering rebirth...")
                SpeciesArchive.extinct(species_id)
                SpeciesArchive.rebirth(species_id)
                champion = None

        logger.info(f"{'='*60}")
        logger.info(f" Species Evolution: {species_cfg.display_name} ({species_id})")
        logger.info(f" Population: {pop_size}, Generations: {n_generations}, "
                    f"Early Stop: {early_stop_patience}")
        logger.info(f" Regime affinity: {species_cfg.regime_affinity}")
        logger.info(f"{'='*60}")

        logger.info(f"Step 1: Loading species elites...")
        elites = SpeciesArchive.load_elites(species_id, max_count=5)
        logger.info(f"  Loaded {len(elites)} elites")

        logger.info(f"Step 2: Initializing species population...")
        population = cls._initialize_species_population(
            species_cfg, pop_size, elites
        )
        logger.info(f"  Initialized {len(population)} genomes")

        logger.info(f"Step 3: Loading data...")
        if cs_df is None:
            cs_df = EvaluationPipeline._load_cs_data()
        if label_df is None:
            label_df = EvaluationPipeline._load_label_data()

        logger.info(f"Step 3.5: Filtering data by regime affinity...")
        if regime_map is None:
            regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)
        cls._regime_map_cache["map"] = regime_map
        cs_filtered, label_filtered = cls._filter_by_regime(
            cs_df, label_df, species_cfg, regime_map=regime_map
        )
        logger.info(f"  Filtered CS: {cs_filtered.shape[0]} rows "
                    f"({cs_filtered['date'].n_unique()} days)")

        best_fitness_history = []
        stagnation = 0
        early_stopped = False

        for gen in range(n_generations):
            cls._evaluate_species_population(
                population, cs_filtered, label_filtered, species_cfg
            )

            fitnesses = [g.fitness_score for g in population]
            gen_best = max(fitnesses)
            gen_avg = sum(fitnesses) / len(fitnesses)
            best_fitness_history.append(gen_best)

            if gen > 0 and gen_best <= best_fitness_history[-2] * 1.001:
                stagnation += 1
            else:
                stagnation = 0

            logger.info(f"  Gen {gen+1}/{n_generations}: "
                        f"best={gen_best:.4f} avg={gen_avg:.4f} "
                        f"stagnation={stagnation}/{early_stop_patience}")

            if stagnation >= early_stop_patience:
                logger.info(f"  EARLY STOP: stagnation {stagnation} >= {early_stop_patience}")
                early_stopped = True
                break

            if gen < n_generations - 1:
                population = cls._next_generation(
                    population, stagnation, pop_size, gen, n_generations
                )

        best_genome = max(population, key=lambda g: g.fitness_score)
        actual_gens = len(best_fitness_history)
        logger.info(f"\n  Species Champion: {best_genome.genome_id} "
                    f"fitness={best_genome.fitness_score:.4f} "
                    f"(gen {actual_gens}/{n_generations}"
                    f"{' early-stopped' if early_stopped else ''})")

        shadow_ok = ShadowValidation.validate(best_genome)

        SpeciesArchive.save_challenger(species_id, best_genome)

        current_champion = SpeciesArchive.load_champion(species_id)
        if current_champion is None or best_genome.fitness_score > current_champion.fitness_score:
            SpeciesArchive.save_champion(species_id, best_genome)
            logger.info(f"  New species champion!")

        SpeciesArchive.cleanup_challengers(species_id, keep=5)

        cls._regime_map_cache.clear()

        import gc
        del cs_filtered, label_filtered, population
        gc.collect()

        return {
            "species_id": species_id,
            "display_name": species_cfg.display_name,
            "champion": best_genome,
            "best_fitness": best_genome.fitness_score,
            "fitness_history": best_fitness_history,
            "shadow_ok": shadow_ok,
            "n_generations": actual_gens,
            "max_generations": n_generations,
            "population_size": pop_size,
            "early_stopped": early_stopped,
        }

    @classmethod
    def run_all(cls, config: Dict = None) -> List[Dict]:
        """运行所有物种的进化（主进程顺序处理，数据只加载一次）。

        内存优化:
        - CS和Label数据只加载一次，所有物种共享
        - 每个物种进化完后gc.collect()清理临时对象
        - 不使用spawn多进程，避免数据重复加载
        """
        species_ids = list(SPECIES_REGISTRY.keys())
        logger.info(f"Sequential species evolution: {len(species_ids)} species (shared data)")

        logger.info("Loading shared CS and Label data...")
        cs_df = EvaluationPipeline._load_cs_data()
        label_df = EvaluationPipeline._load_label_data()
        regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)

        results = []
        for i, species_id in enumerate(species_ids):
            logger.info(f"\n[{i+1}/{len(species_ids)}] Evolving {species_id}...")
            try:
                result = cls.run(species_id, config,
                                 cs_df=cs_df, label_df=label_df,
                                 regime_map=regime_map)
                results.append(result)
            except Exception as e:
                logger.error(f"Species {species_id} evolution failed: {e}")
                results.append({"species_id": species_id, "error": str(e)})

            import gc
            gc.collect()

        del cs_df, label_df, regime_map
        gc.collect()

        return results

    @classmethod
    def run_daily(cls, config: Dict = None) -> List[Dict]:
        """日常快速进化 — 使用daily参数（小种群、少代数、快速适应）。"""
        cfg = config or {}
        cfg["mode"] = "daily"
        return cls.run_all(cfg)

    @classmethod
    def _initialize_species_population(cls, species_cfg: SpeciesConfig,
                                        pop_size: int,
                                        elites: List[Genome]) -> List[Genome]:
        """按物种约束初始化种群。"""
        n_elite = max(1, int(pop_size * 0.10))
        n_mutated = max(1, int(pop_size * 0.40))
        n_random = pop_size - n_elite - n_mutated

        population = []

        if elites:
            sorted_elites = sorted(elites, key=lambda g: g.fitness_score, reverse=True)
            for i in range(min(n_elite, len(sorted_elites))):
                genome = GenomeSerializer.from_dict(GenomeSerializer.to_dict(sorted_elites[i]))
                genome.generation = 0
                genome.parent_ids = [sorted_elites[i].genome_id]
                population.append(genome)
        while len(population) < n_elite:
            population.append(cls._create_species_default_genome(species_cfg))

        from trainer.ecology.evolution.mutation.gaussian import GaussianMutator
        for i in range(n_mutated):
            parent = random.choice(population[:n_elite]) if population else cls._create_species_default_genome(species_cfg)
            mutated = GaussianMutator.mutate(parent, mutation_rate=0.5, scale=1.5)
            mutated.parent_ids = [parent.genome_id]
            population.append(mutated)

        for i in range(n_random):
            population.append(cls._create_species_random_genome(species_cfg))

        for genome in population:
            GenomeValidator.clamp(genome)

        return population

    @classmethod
    def _create_species_default_genome(cls, species_cfg: SpeciesConfig) -> Genome:
        """创建物种默认Genome（基于物种因子偏好）。"""
        factors = {}
        for name, params in DEFAULT_FACTOR_PARAMS.items():
            if species_cfg.factor_blacklist and name in species_cfg.factor_blacklist:
                factors[name] = FactorGene(name=name, enabled=False, weight=0.0, params=dict(params))
                continue
            bias = species_cfg.factor_bias.get(name, 1.0)
            base_weight = round(random.uniform(0.5, 1.5) * bias, 2)
            factors[name] = FactorGene(
                name=name, enabled=True,
                weight=base_weight,
                params=dict(params),
            )

        topk_min, topk_max = species_cfg.topk_range
        reb_min, reb_max = species_cfg.rebalance_range

        return Genome(
            factor_genome=FactorGenome(factors=factors),
            cs_genome=CSGenome(),
            portfolio_genome=PortfolioGenome(
                topk=random.randint(topk_min, topk_max),
                rebalance_days=random.randint(reb_min, reb_max),
                concentration_mode=random.choice(species_cfg.concentration_preference),
            ),
            ecology_genome=EcologyGenome(),
        )

    @classmethod
    def _create_species_random_genome(cls, species_cfg: SpeciesConfig) -> Genome:
        """创建物种随机Genome。"""
        factors = {}
        for name, params in DEFAULT_FACTOR_PARAMS.items():
            if species_cfg.factor_blacklist and name in species_cfg.factor_blacklist:
                factors[name] = FactorGene(name=name, enabled=False, weight=0.0, params=dict(params))
                continue
            if species_cfg.factor_whitelist and name not in species_cfg.factor_whitelist:
                enabled = random.random() < 0.2
            else:
                enabled = random.random() < 0.7

            bias = species_cfg.factor_bias.get(name, 1.0)
            weight = round(random.uniform(-1.5, 1.5) * bias, 2) if enabled else 0.0
            factors[name] = FactorGene(
                name=name, enabled=enabled, weight=weight,
                params={k: round(random.uniform(max(0.5, v*0.5), v*1.5), 2)
                        if isinstance(v, float) else random.randint(max(1, v-5), v+5)
                        for k, v in params.items()},
            )

        enabled_count = sum(1 for f in factors.values() if f.enabled)
        if enabled_count < 3:
            disabled = [n for n, f in factors.items() if not f.enabled]
            for name in random.sample(disabled, min(3 - enabled_count, len(disabled))):
                bias = species_cfg.factor_bias.get(name, 1.0)
                factors[name].enabled = True
                factors[name].weight = round(random.uniform(0.5, 1.5) * bias, 2)

        regime_aware = RegimeAwareGenome(enabled=random.random() < 0.3)
        if regime_aware.enabled:
            for regime in RegimeAwareGenome.REGIME_TYPES:
                regime_aware.regime_weights[regime] = {}
                for name, fg in factors.items():
                    if fg.enabled:
                        regime_aware.regime_weights[regime][name] = round(random.uniform(-1.5, 1.5), 2)

        topk_min, topk_max = species_cfg.topk_range
        reb_min, reb_max = species_cfg.rebalance_range

        return Genome(
            factor_genome=FactorGenome(factors=factors),
            cs_genome=CSGenome(
                rank_method=random.choice(CSGenome.RANK_METHODS),
                combine_method=random.choice(CSGenome.COMBINE_METHODS),
                neutralization=random.choice(CSGenome.NEUTRALIZATION_METHODS),
            ),
            portfolio_genome=PortfolioGenome(
                topk=random.randint(topk_min, topk_max),
                rebalance_days=random.randint(reb_min, reb_max),
                max_position=round(random.uniform(0.01, 0.08), 3),
                sector_cap=round(random.uniform(0.10, 0.40), 2),
                rebalance_mode=random.choice(PortfolioGenome.REBALANCE_MODES),
                concentration_mode=random.choice(species_cfg.concentration_preference),
            ),
            ecology_genome=EcologyGenome(
                crowding_penalty=round(random.uniform(0.1, 1.5), 2),
                entropy_target=round(random.uniform(0.2, 0.8), 2),
                diversification_weight=round(random.uniform(0.2, 1.5), 2),
                allocation_temperature=round(random.uniform(0.5, 3.0), 2),
            ),
            regime_aware_genome=regime_aware,
        )

    @classmethod
    def _filter_by_regime(cls, cs_df: pl.DataFrame,
                          label_df: pl.DataFrame,
                          species_cfg: SpeciesConfig,
                          regime_map: dict = None) -> tuple:
        """过滤CS和Label数据，仅保留物种偏好的regime日期。"""
        if not species_cfg.regime_affinity:
            return cs_df, label_df

        if regime_map is None:
            regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)

        preferred_dates = set()
        for regime, affinity in species_cfg.regime_affinity.items():
            if affinity > 0:
                preferred_dates.update(
                    d for d, r in regime_map.items() if r == regime
                )

        if not preferred_dates:
            return cs_df, label_df

        cs_dates = set(str(d) for d in cs_df["date"].unique().to_list())
        overlap = cs_dates & preferred_dates
        if not overlap:
            logger.warning(f"No overlap between species regime dates and CS data, using all data")
            return cs_df, label_df

        from datetime import date as date_type
        filter_dates = set()
        for d_str in overlap:
            try:
                if "T" in d_str:
                    filter_dates.add(date_type.fromisoformat(d_str[:10]))
                else:
                    filter_dates.add(date_type.fromisoformat(d_str))
            except Exception:
                pass

        cs_filtered = cs_df.filter(pl.col("date").is_in(list(filter_dates)))
        label_filtered = label_df
        if label_df is not None and not label_df.is_empty():
            label_filtered = label_df.filter(pl.col("date").is_in(list(filter_dates)))

        n_original = cs_df["date"].n_unique()
        n_filtered = cs_filtered["date"].n_unique()
        logger.info(f"  Regime filter: {n_original} → {n_filtered} days "
                    f"({n_filtered/n_original*100:.1f}%)")

        return cs_filtered, label_filtered

    @classmethod
    def _evaluate_species_population(cls, population: List[Genome],
                                      cs_df: pl.DataFrame,
                                      label_df: pl.DataFrame,
                                      species_cfg: SpeciesConfig) -> None:
        """评估物种种群，使用物种特定的fitness权重。

        Core物种: 使用survival fitness（regime consistency + cross-era survival）
        Hunter物种: 使用hunter fitness + anti-consensus压力（仅top候选者）
        """
        for genome in population:
            EvaluationPipeline.evaluate(genome, cs_df, label_df,
                                        species_id=species_cfg.species_id)

            if not genome.fitness_details:
                genome.fitness_details["species_id"] = species_cfg.species_id
                continue

            fd = genome.fitness_details

            if species_cfg.layer == "hunter" and species_cfg.hunter_fitness_weights:
                core_champs = SpeciesArchive.load_all_champions()
                core_champs = {sid: g for sid, g in core_champs.items()
                               if sid in get_core_species()}
                cls._apply_hunter_fitness(genome, fd, species_cfg, cs_df, core_champs)
            elif species_cfg.fitness_weights and "reward" in fd and "penalty" in fd:
                cls._apply_core_fitness(genome, fd, species_cfg, cs_df, label_df)

            genome.fitness_details["species_id"] = species_cfg.species_id
            genome.fitness_details["layer"] = species_cfg.layer

            import gc
            gc.collect()

    @classmethod
    def _apply_core_fitness(cls, genome: Genome, fd: Dict,
                             species_cfg: SpeciesConfig,
                             cs_df: pl.DataFrame,
                             label_df: pl.DataFrame) -> None:
        """Core物种fitness：survival-oriented，重视稳定性和跨时代生存。"""
        w_ic = species_cfg.fitness_weights.get("w_ic", 0.20)
        w_sharpe = species_cfg.fitness_weights.get("w_sharpe", 0.20)

        mean_ic = fd.get("mean_ic", 0.0)
        sharpe = fd.get("sharpe", 0.0)

        ic_component = w_ic * cls._normalize(mean_ic, -0.1, 0.15)
        sharpe_component = w_sharpe * cls._normalize(sharpe, -2.0, 4.0)

        adjustment = (ic_component + sharpe_component) * 0.3

        regime_consistency = cls._compute_regime_consistency(
            genome, cs_df, label_df, species_cfg
        )
        fd["regime_consistency"] = round(regime_consistency, 4)
        adjustment += regime_consistency * 0.15

        cross_era_survival = cls._compute_cross_era_survival(
            genome, cs_df, label_df
        )
        fd["cross_era_survival"] = round(cross_era_survival, 4)
        adjustment += cross_era_survival * 0.10

        genome.fitness_score = genome.fitness_score + adjustment

    @classmethod
    def _apply_hunter_fitness(cls, genome: Genome, fd: Dict,
                               species_cfg: SpeciesConfig,
                               cs_df: pl.DataFrame = None,
                               core_champions: Dict = None) -> None:
        """Hunter物种fitness V2: Anti-Convergence设计。

        核心公式: 40% IC + 20% Sharpe + 20% SmallCap Exposure + 20% Uniqueness

        解决Alpha Convergence问题:
        - 旧版: Sharpe权重过高 → GA自然学习大盘低波Alpha → 所有物种选茅台
        - 新版: 强制20%小盘暴露 + 20%独特性 → Hunter被迫寻找Core没发现的机会
        """
        hfw = species_cfg.hunter_fitness_weights
        w_ic = hfw.get("w_ic", 0.40)
        w_sharpe = hfw.get("w_sharpe", 0.20)
        w_smallcap = hfw.get("w_smallcap_exposure", 0.20)
        w_uniqueness = hfw.get("w_uniqueness", 0.20)
        p_drawdown = hfw.get("p_drawdown", 0.10)
        p_crowding = hfw.get("p_crowding", 0.15)

        mean_ic = fd.get("mean_ic", 0.0)
        sharpe = fd.get("sharpe", 0.0)
        max_drawdown = abs(fd.get("max_drawdown", 0.0))

        ic_component = w_ic * cls._normalize(mean_ic, -0.05, 0.15)
        sharpe_component = w_sharpe * cls._normalize(sharpe, -1.0, 4.0)

        smallcap_exposure = cls._compute_smallcap_exposure(fd)
        fd["smallcap_exposure"] = round(smallcap_exposure, 4)
        smallcap_component = w_smallcap * smallcap_exposure

        stock_uniqueness = cls._compute_stock_uniqueness(fd, core_champions)
        fd["stock_uniqueness"] = round(stock_uniqueness, 4)
        uniqueness_component = w_uniqueness * stock_uniqueness

        drawdown_norm = cls._normalize(max_drawdown, 0.0, 0.3)

        crowding_penalty = cls._compute_stock_crowding_penalty(fd, species_cfg)
        fd["stock_crowding_penalty"] = round(crowding_penalty, 4)

        hunter_score = (
            ic_component
            + sharpe_component
            + smallcap_component
            + uniqueness_component
            - p_drawdown * drawdown_norm
            - p_crowding * crowding_penalty
        )

        constraint_violation = cls._apply_hunter_constraints(fd, species_cfg)
        fd["constraint_violation"] = round(constraint_violation, 4)
        hunter_score -= constraint_violation

        theme_bonus = cls._compute_theme_bonus(fd, species_cfg)
        fd["theme_bonus"] = round(theme_bonus, 4)
        hunter_score += theme_bonus * 0.10

        fd["regime_consistency"] = 0.0
        fd["cross_era_survival"] = 0.0

        genome.fitness_score = genome.fitness_score + hunter_score * 0.5

    @classmethod
    def _compute_upside_capture(cls, fd: Dict) -> float:
        """计算上行捕获率：收益中正收益占比。

        高upside_capture意味着策略在盈利时赚得多（爆发力强）。
        """
        sharpe = fd.get("sharpe", 0.0)
        ann_return = fd.get("annual_return", 0.0)
        mean_ic = fd.get("mean_ic", 0.0)
        ic_hit_rate = fd.get("ic_hit_rate", 0.5)

        if ann_return > 0 and sharpe > 0:
            return_to_risk = min(1.0, ann_return / (abs(fd.get("max_drawdown", 0.01)) + 0.01))
            ic_quality = min(1.0, mean_ic * 10) if mean_ic > 0 else 0.0
            hit_bonus = ic_hit_rate if ic_hit_rate > 0.5 else 0.0
            capture = return_to_risk * 0.4 + ic_quality * 0.3 + hit_bonus * 0.3
            return min(1.0, capture)
        elif ann_return > 0:
            return min(0.5, ann_return * 2)
        else:
            return 0.0

    @classmethod
    def _compute_smallcap_exposure(cls, fd: Dict) -> float:
        """计算持仓的小盘暴露度 — 基于实际持仓市值分布而非因子推断。

        smallcap_exposure = zz1000_weight - hs300_weight
        加上 micro_cap + small_cap 的持仓比例。

        贵州茅台: hs300=1, zz1000=0, mega_cap → exposure ≈ -1.0 (严重惩罚)
        某小盘股: hs300=0, zz1000=1, small_cap → exposure ≈ 1.0 (奖励)
        """
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is None:
                return 0.0

            portfolio_symbols = fd.get("portfolio_symbols", [])
            if not portfolio_symbols:
                return 0.0

            portfolio_meta = meta.filter(pl.col("symbol").is_in(portfolio_symbols))
            if portfolio_meta.is_empty():
                return 0.0

            total = portfolio_meta.height

            n_hs300 = portfolio_meta.filter(pl.col("in_hs300") == 1).height
            n_zz1000 = portfolio_meta.filter(pl.col("in_zz1000") == 1).height

            hs300_ratio = n_hs300 / max(1, total)
            zz1000_ratio = n_zz1000 / max(1, total)

            index_exposure = zz1000_ratio - hs300_ratio

            size_exposure = 0.0
            if "size_class" in portfolio_meta.columns:
                size_dist = portfolio_meta.group_by("size_class").len()
                for row in size_dist.iter_rows(named=True):
                    sc = row["size_class"]
                    cnt = row["len"]
                    if sc == "micro_cap":
                        size_exposure += (cnt / total) * 1.0
                    elif sc == "small_cap":
                        size_exposure += (cnt / total) * 0.7
                    elif sc == "mid_cap":
                        size_exposure += (cnt / total) * 0.2
                    elif sc == "large_cap":
                        size_exposure += (cnt / total) * -0.3
                    elif sc == "mega_cap":
                        size_exposure += (cnt / total) * -0.5

            exposure = index_exposure * 0.4 + size_exposure * 0.6

            return float(max(-1.0, min(1.0, exposure)))
        except Exception:
            return 0.0

    @classmethod
    def _compute_stock_uniqueness(cls, fd: Dict,
                                   core_champions: Dict = None) -> float:
        """计算持仓与Core物种的Jaccard差异性 — 基于实际持仓而非因子权重。

        如果Hunter选的股票和Core选的股票重叠>50% → 惩罚
        如果Hunter选的股票Core没选 → 奖励

        这是解决Alpha Convergence的关键机制。
        """
        try:
            portfolio_symbols = set(fd.get("portfolio_symbols", []))
            if not portfolio_symbols:
                return 0.0

            if core_champions is None:
                core_champions = SpeciesArchive.load_all_champions()
                core_champions = {sid: g for sid, g in core_champions.items()
                                  if sid in get_core_species()}

            if not core_champions:
                return 0.5

            core_stock_sets = []
            for core_id, core_genome in core_champions.items():
                if core_genome.fitness_details:
                    core_symbols = set(
                        core_genome.fitness_details.get("portfolio_symbols", [])
                    )
                    if core_symbols:
                        core_stock_sets.append(core_symbols)

            if not core_stock_sets:
                return 0.5

            jaccards = []
            for core_set in core_stock_sets:
                intersection = len(portfolio_symbols & core_set)
                union = len(portfolio_symbols | core_set)
                if union > 0:
                    jaccards.append(intersection / union)

            if not jaccards:
                return 0.5

            avg_jaccard = sum(jaccards) / len(jaccards)

            uniqueness = 1.0 - avg_jaccard

            return float(max(0.0, min(1.0, uniqueness)))
        except Exception:
            return 0.3

    @classmethod
    def _compute_stock_crowding_penalty(cls, fd: Dict,
                                         species_cfg: SpeciesConfig) -> float:
        """计算Stock Crowding Penalty — 物种间持仓重叠惩罚。

        如果多个物种都选了同一只股票 → 那只股票的Alpha已被充分挖掘
        → 惩罚选这些拥挤股票的物种。

        这是防止Alpha Consensus的核心机制。
        """
        try:
            portfolio_symbols = set(fd.get("portfolio_symbols", []))
            if not portfolio_symbols:
                return 0.0

            all_champions = SpeciesArchive.load_all_champions()
            if not all_champions:
                return 0.0

            other_species_stocks = []
            for sid, champ in all_champions.items():
                if sid == species_cfg.species_id:
                    continue
                if champ.fitness_details:
                    other_symbols = set(
                        champ.fitness_details.get("portfolio_symbols", [])
                    )
                    if other_symbols:
                        other_species_stocks.append(other_symbols)

            if not other_species_stocks:
                return 0.0

            stock_crowd_count = {}
            for sym in portfolio_symbols:
                count = 0
                for other_set in other_species_stocks:
                    if sym in other_set:
                        count += 1
                stock_crowd_count[sym] = count

            n_other = len(other_species_stocks)
            if n_other == 0:
                return 0.0

            crowded_stocks = sum(
                1 for sym, count in stock_crowd_count.items()
                if count >= n_other * 0.5
            )
            crowded_ratio = crowded_stocks / max(1, len(portfolio_symbols))

            if crowded_ratio > 0.3:
                return (crowded_ratio - 0.3) * 1.5
            return 0.0
        except Exception:
            return 0.0

    @classmethod
    def _apply_hunter_constraints(cls, fd: Dict,
                                   species_cfg: SpeciesConfig) -> float:
        """应用Hunter硬约束 — 违反约束的惩罚。

        约束:
        - max_hs300_ratio: HS300暴露上限 (超过→惩罚)
        - max_single_market_cap_wan: 单股最大流通市值 (超过→惩罚)
        - ban_top_n_by_cap: 市值排名前N禁止买入
        - ban_size_classes: 禁止的size_class列表 (持有→惩罚)
        """
        try:
            from engines.ecology.metadata_engine import MetadataEngine

            constraints = species_cfg.hunter_constraints
            if not constraints:
                return 0.0

            portfolio_symbols = fd.get("portfolio_symbols", [])
            if not portfolio_symbols:
                return 0.0

            meta = MetadataEngine.load_stock_meta()
            if meta is None:
                return 0.0

            portfolio_meta = meta.filter(pl.col("symbol").is_in(portfolio_symbols))
            if portfolio_meta.is_empty():
                return 0.0

            total = portfolio_meta.height
            violation = 0.0

            max_hs300 = constraints.get("max_hs300_ratio", 0.30)
            if "in_hs300" in portfolio_meta.columns:
                hs300_ratio = portfolio_meta.filter(pl.col("in_hs300") == 1).height / max(1, total)
                if hs300_ratio > max_hs300:
                    violation += (hs300_ratio - max_hs300) * 5.0

            max_mcap = constraints.get("max_single_market_cap_wan", 20000000)
            if "float_market_cap" in portfolio_meta.columns:
                over_cap = portfolio_meta.filter(
                    pl.col("float_market_cap") > max_mcap
                ).height
                over_ratio = over_cap / max(1, total)
                if over_ratio > 0.05:
                    violation += (over_ratio - 0.05) * 4.0

            ban_top_n = constraints.get("ban_top_n_by_cap", 300)
            if "float_market_cap" in meta.columns:
                top_n_symbols = set(
                    meta.sort("float_market_cap", descending=True)
                    .head(ban_top_n)["symbol"].to_list()
                )
                banned_count = sum(1 for s in portfolio_symbols if s in top_n_symbols)
                banned_ratio = banned_count / max(1, total)
                if banned_ratio > 0.05:
                    violation += (banned_ratio - 0.05) * 4.0

            ban_classes = constraints.get("ban_size_classes", [])
            if ban_classes and "size_class" in portfolio_meta.columns:
                banned_in_class = portfolio_meta.filter(pl.col("size_class").is_in(ban_classes))
                banned_class_ratio = banned_in_class.height / max(1, total)
                if banned_class_ratio > 0.05:
                    violation += (banned_class_ratio - 0.05) * 5.0

            return float(min(3.0, violation))
        except Exception:
            return 0.0

    @classmethod
    def _compute_theme_bonus(cls, fd: Dict, species_cfg: SpeciesConfig) -> float:
        """行业轮动+主题热度奖励 — Hunter优先在强势行业捕猎。

        双重奖励:
        1. 主题热度: 持仓与当前热门主题(AI/算力/军工等)对齐
        2. 行业动量: 持仓所在行业处于轮动强势期
        """
        try:
            portfolio_symbols = fd.get("portfolio_symbols", [])
            if not portfolio_symbols:
                return 0.0

            bonus = 0.0

            try:
                from engines.ecology.theme_engine import ThemeEngine
                theme_map = ThemeEngine.load_theme_exposure()
                if theme_map is not None:
                    portfolio_themes = theme_map.filter(pl.col("symbol").is_in(portfolio_symbols))
                    if not portfolio_themes.is_empty():
                        theme_cols = [c for c in portfolio_themes.columns if c.startswith("theme_")]
                        if theme_cols:
                            avg_exposure = portfolio_themes.select(
                                [pl.col(c).mean() for c in theme_cols]
                            )
                            hot_themes = ThemeEngine.get_hot_themes(3)
                            if hot_themes:
                                for hot in hot_themes:
                                    col = f"theme_{hot['theme']}"
                                    if col in avg_exposure.columns:
                                        val = avg_exposure[col][0]
                                        if val is not None:
                                            bonus += float(val) * min(1.0, max(0.0, hot["momentum"] + 0.5))
            except Exception:
                pass

            try:
                from engines.ecology.rotation_engine import RotationEngine
                from engines.ecology.metadata_engine import MetadataEngine
                meta = MetadataEngine.load_stock_meta()
                if meta is not None:
                    portfolio_meta = meta.filter(pl.col("symbol").is_in(portfolio_symbols))
                    if not portfolio_meta.is_empty() and "industry_name" in portfolio_meta.columns:
                        hot_industries = RotationEngine.get_hot_industries(5)
                        if hot_industries:
                            hot_names = set(h.get("sector_name", "") for h in hot_industries)
                            in_hot = portfolio_meta.filter(
                                pl.col("industry_name").is_in(hot_names)
                            ).height
                            hot_ratio = in_hot / max(1, portfolio_meta.height)
                            bonus += hot_ratio * 0.3
            except Exception:
                pass

            return min(0.5, bonus)
        except Exception:
            return 0.0

    @classmethod
    def _compute_regime_consistency(cls, genome: Genome,
                                    cs_df: pl.DataFrame,
                                    label_df: pl.DataFrame,
                                    species_cfg: SpeciesConfig) -> float:
        """计算物种在其偏好regime下的IC一致性。

        在物种偏好的regime日期中，IC_IR越高 → consistency越高。
        返回 [0, 1] 之间的分数。
        """
        if not species_cfg.regime_affinity or cs_df.is_empty():
            return 0.5

        try:
            regime_map = cls._regime_map_cache.get("map")
            if regime_map is None:
                regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)
                cls._regime_map_cache["map"] = regime_map
            preferred_dates = set()
            for regime, affinity in species_cfg.regime_affinity.items():
                if affinity > 0:
                    preferred_dates.update(
                        d for d, r in regime_map.items() if r == regime
                    )
            if not preferred_dates:
                return 0.5

            fd = genome.fitness_details or {}
            ic_ir = fd.get("ic_ir", 0.0)
            mean_ic = fd.get("mean_ic", 0.0)

            if mean_ic > 0 and ic_ir > 0:
                consistency = min(1.0, ic_ir / 2.0)
            elif mean_ic > 0:
                consistency = 0.3
            else:
                consistency = 0.0

            return consistency
        except Exception:
            return 0.5

    @classmethod
    def _compute_cross_era_survival(cls, genome: Genome,
                                     cs_df: pl.DataFrame,
                                     label_df: pl.DataFrame) -> float:
        """轻量级跨时代生存检验。

        将数据分为前后两半，检查后半段IC是否为正。
        使用直接因子加权计算IC，不调用PortfolioReplay。
        """
        if cs_df.is_empty() or label_df.is_empty():
            return 0.5

        try:
            dates = sorted(cs_df["date"].unique().to_list())
            if len(dates) < 40:
                return 0.5

            mid = len(dates) // 2
            mid_date = dates[mid]

            later_cs = cs_df.filter(pl.col("date") >= mid_date)
            later_label = label_df.filter(pl.col("date") >= mid_date)

            if later_cs.is_empty() or later_label.is_empty():
                return 0.5

            factor_weights = {}
            if genome.factor_genome and genome.factor_genome.factors:
                for name, gene in genome.factor_genome.factors.items():
                    if gene.enabled and name in later_cs.columns:
                        factor_weights[name] = gene.weight

            if not factor_weights:
                return 0.5

            score_exprs = []
            for col_name, weight in factor_weights.items():
                col = pl.col(col_name).cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
                mean_val = col.mean()
                std_val = col.std() + 1e-8
                score_exprs.append(((col - mean_val) / std_val * weight))

            if len(score_exprs) == 1:
                alpha_expr = score_exprs[0].alias("alpha_score")
            else:
                alpha_expr = (sum(score_exprs[1:], score_exprs[0])).alias("alpha_score")

            scored = later_cs.with_columns(alpha_expr)

            label_col = "excess_return_1d" if "excess_return_1d" in later_label.columns else "future_return_1d"
            if label_col not in later_label.columns:
                return 0.5

            merged = scored.select(["symbol", "alpha_score"]).join(
                later_label.select(["symbol", label_col]),
                on="symbol", how="inner"
            )
            if merged.height < 30:
                return 0.5

            ic_val = merged.select(
                pl.corr("alpha_score", label_col, method="spearman").alias("ic")
            )["ic"][0]

            if ic_val is None:
                return 0.5

            if ic_val > 0.03:
                return 1.0
            elif ic_val > 0:
                return 0.5
            else:
                return 0.0
        except Exception:
            return 0.5

    @classmethod
    def _next_generation(cls, population: List[Genome], stagnation: int,
                          pop_size: int, current_gen: int,
                          total_gen: int) -> List[Genome]:
        """生成下一代"""
        elites = ElitismSelection.select(population)
        n_breed = pop_size - len(elites)
        parents = TournamentSelection.select(population, n_breed * 2)

        children = []
        for i in range(0, len(parents) - 1, 2):
            child_a, child_b = OrthogonalCrossover.crossover(parents[i], parents[i + 1])
            child_a = AdaptiveMutator.mutate(child_a, stagnation_generations=stagnation,
                                              current_generation=current_gen,
                                              total_generations=total_gen)
            child_b = AdaptiveMutator.mutate(child_b, stagnation_generations=stagnation,
                                              current_generation=current_gen,
                                              total_generations=total_gen)
            children.extend([child_a, child_b])

        new_population = elites + children[:pop_size - len(elites)]
        return new_population

    @staticmethod
    def _normalize(value: float, lo: float, hi: float) -> float:
        if hi == lo:
            return 0.5
        return max(0.0, min(1.0, (value - lo) / (hi - lo)))
