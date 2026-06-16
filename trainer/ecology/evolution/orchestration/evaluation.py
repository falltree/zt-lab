"""Evaluation Pipeline - Genome评估流水线。

Genome → Load CS → Replay → Fitness → Genome (updated)

完整流程:
1. 加载CS数据 (streaming, 按时间范围)
2. 加载Label数据
3. PortfolioReplay (向量化组合回放)
4. Fitness Evaluation (reward - penalty)
5. 更新Genome fitness
"""
import polars as pl
from typing import Dict, Optional
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
from trainer.ecology.evolution.fitness.final_score import FinalScore
from trainer.ecology.evolution.fitness.drawdown import DrawdownFitness
from trainer.ecology.evolution.fitness.crowding import CrowdingFitness
from trainer.ecology.evolution.fitness.entropy import EntropyFitness
from trainer.ecology.evolution.fitness.ecology_score import EcologyScore
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("evaluation", "trainhub")


class EvaluationPipeline:
    """Genome评估流水线 - 真实CS数据+Replay+Fitness"""

    # 评估默认时间范围 (2年回测)
    DEFAULT_N_YEARS = 2

    @classmethod
    def evaluate(cls, genome: Genome, cs_df: pl.DataFrame = None,
                 label_df: pl.DataFrame = None,
                 ecology_reports: Dict = None,
                 population=None,
                 species_id: str = None) -> Genome:
        """评估一个Genome的适应度。

        Args:
            genome: Alpha基因组
            cs_df: CS数据 (如未提供则自动加载)
            label_df: 标签数据 (如未提供则自动加载)
            ecology_reports: 生态报告 (可选)

        Returns:
            更新了fitness_score的Genome
        """
        # 1. 加载数据 (如未提供)
        if cs_df is None:
            cs_df = cls._load_cs_data()
        if label_df is None:
            label_df = cls._load_label_data()

        if cs_df.is_empty():
            logger.warning(f"Genome {genome.genome_id}: CS data is empty, using fallback fitness")
            genome.fitness_score = 0.0
            return genome

        # 2. PortfolioReplay
        allowed_groups = None
        if species_id:
            from trainer.ecology.species.species_config import SPECIES_REGISTRY
            cfg = SPECIES_REGISTRY.get(species_id)
            if cfg and cfg.allowed_factor_groups:
                allowed_groups = cfg.allowed_factor_groups

        replay_result = PortfolioReplay.replay(cs_df, genome, label_df,
                                                allowed_groups=allowed_groups)

        # 3. 构建metrics字典
        metrics = cls._build_metrics(genome, replay_result, ecology_reports, population=population)

        # 4. FinalScore
        fitness = FinalScore.compute(genome, metrics)

        # 5. Store portfolio_symbols in fitness_details for Hunter fitness
        try:
            last_date = cs_df["date"].max()
            last_day_cs = cs_df.filter(pl.col("date") == last_date)
            if not last_day_cs.is_empty():
                factor_weights = PortfolioReplay._build_factor_weights(genome, last_day_cs.columns, allowed_groups)
                alpha_col = "alpha_score_eval"
                exprs = []
                for col_name, weight in factor_weights.items():
                    if col_name in last_day_cs.columns and weight != 0.0:
                        exprs.append(pl.col(col_name).cast(pl.Float64) * weight)
                if exprs:
                    combined = exprs[0]
                    for e in exprs[1:]:
                        combined = combined + e
                    last_day_cs = last_day_cs.with_columns(combined.alias(alpha_col))
                    topk = genome.portfolio_genome.topk if hasattr(genome, 'portfolio_genome') and genome.portfolio_genome else 20
                    top_stocks = last_day_cs.sort(alpha_col, descending=True).head(topk)
                    if "symbol" in top_stocks.columns:
                        genome.fitness_details["portfolio_symbols"] = top_stocks["symbol"].to_list()
        except Exception:
            pass

        logger.info(f"Genome {genome.genome_id}: fitness={fitness:.4f} "
                    f"ann_ret={metrics['annual_return']:.4f} "
                    f"sharpe={metrics['sharpe']:.2f} "
                    f"ic={metrics['mean_ic']:.4f} "
                    f"mdd={metrics['drawdown_penalty']:.4f}")

        return genome

    @classmethod
    def evaluate_population(cls, population, cs_df: pl.DataFrame = None,
                            label_df: pl.DataFrame = None) -> list:
        """批量评估种群。

        共享CS/Label数据加载，避免重复IO。
        """
        if cs_df is None:
            cs_df = cls._load_cs_data()
        if label_df is None:
            label_df = cls._load_label_data()

        for genome in population:
            if genome.fitness_score == 0.0:
                cls.evaluate(genome, cs_df, label_df, population=population)

        return population

    @classmethod
    def _build_metrics(cls, genome: Genome, replay_result: Dict,
                       ecology_reports: Dict = None, population=None) -> Dict:
        """从Replay结果构建完整的metrics字典"""
        # 基础指标来自Replay
        annual_return = replay_result.get("annual_return", 0.0)
        sharpe = replay_result.get("sharpe", 0.0)
        mean_ic = replay_result.get("mean_ic", 0.0)
        ic_ir = replay_result.get("ic_ir", 0.0)
        max_drawdown = replay_result.get("max_drawdown", 0.0)
        avg_turnover = replay_result.get("avg_turnover", 0.0)

        # Drawdown penalty (指数级惩罚)
        drawdown_penalty = DrawdownFitness.compute(
            replay_result.get("portfolio_history", pl.DataFrame())
        )

        # Turnover penalty
        turnover_penalty = min(1.0, avg_turnover * 2.0)  # 换手率>50%开始惩罚

        # Ecology metrics
        ecology_score = EcologyScore.compute(genome, ecology_reports)
        crowding_penalty = CrowdingFitness.compute(genome, ecology_reports)
        entropy_collapse = 1.0 - EntropyFitness.compute(genome, ecology_reports)

        # Diversity gain (基于启用因子的多样性)
        enabled_factors = [g for g in genome.factor_genome.factors.values() if g.enabled]
        n_enabled = len(enabled_factors)
        diversity_gain = min(1.0, n_enabled / 8.0)  # 8个因子=满分

        # Exposure drift (简化: 基于权重分散度)
        weights = [abs(g.weight) for g in enabled_factors]
        if weights:
            import numpy as np
            exposure_drift = min(1.0, np.std(weights) / (np.mean(weights) + 1e-8))
        else:
            exposure_drift = 1.0

        # Regime fragility (简化: 基于IC稳定性)
        regime_fragility = max(0.0, 1.0 - replay_result.get("ic_hit_rate", 0.5))

        # Diversity penalty
        diversity_penalty = 0.0
        if population is not None:
            from trainer.ecology.evolution.fitness.diversity_penalty import DiversityPenalty
            diversity_penalty = DiversityPenalty.compute(genome, population)

        return {
            "annual_return": annual_return,
            "sharpe": sharpe,
            "mean_ic": mean_ic,
            "ic_ir": ic_ir,
            "ecology_score": ecology_score,
            "diversity_gain": diversity_gain,
            "turnover_penalty": turnover_penalty,
            "drawdown_penalty": drawdown_penalty,
            "crowding_penalty": crowding_penalty,
            "exposure_drift": exposure_drift,
            "entropy_collapse": entropy_collapse,
            "regime_fragility": regime_fragility,
            "diversity_penalty": diversity_penalty,
        }

    @classmethod
    def _load_cs_data(cls) -> pl.DataFrame:
        """加载CS数据 (最近2年)"""
        try:
            from trainer.loader import load_cs
            cs_df = load_cs("daily", n_years=cls.DEFAULT_N_YEARS)
            if cs_df is not None and not cs_df.is_empty():
                # 移除分区列
                drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
                if drop_cols:
                    cs_df = cs_df.drop(drop_cols)
                logger.info(f"Loaded CS data: {cs_df.shape[0]} rows, {cs_df.shape[1]} cols")
                return cs_df
            return pl.DataFrame()
        except Exception as e:
            logger.error(f"Failed to load CS data: {e}")
            return pl.DataFrame()

    @classmethod
    def _load_label_data(cls) -> pl.DataFrame:
        """加载Label数据"""
        try:
            from pathlib import Path
            label_dir = PathGuard.get_project_root() / "storage" / "labels" / "daily"
            if not label_dir.exists():
                logger.debug("Label directory not found")
                return pl.DataFrame()

            label_df = pl.scan_parquet(str(label_dir) + "/**/*.parquet").collect()
            if not label_df.is_empty():
                drop_cols = [c for c in ["year", "month"] if c in label_df.columns]
                if drop_cols:
                    label_df = label_df.drop(drop_cols)
                logger.info(f"Loaded Label data: {label_df.shape[0]} rows")
                return label_df
            return pl.DataFrame()
        except Exception as e:
            logger.warning(f"Failed to load Label data: {e}")
            return pl.DataFrame()
