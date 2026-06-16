"""IC Fitness - 基于IC的适应度评估。

使用因子组→CS列映射，计算加权Alpha Score与excess_return_1d的Spearman IC。
"""
import numpy as np
import polars as pl
from typing import Dict
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.replay.portfolio_replay import FACTOR_GROUP_COLUMNS


class ICFitness:
    """IC适应度评估器"""

    @classmethod
    def compute(cls, cs_df: pl.DataFrame, genome: Genome,
                label_col: str = "excess_return_1d") -> Dict:
        """计算IC相关指标。

        Args:
            cs_df: CS数据 (含因子列 + date + symbol)
            genome: Alpha基因组
            label_col: 标签列名

        Returns:
            {mean_ic, ic_ir, ic_hit_rate}
        """
        if cs_df.is_empty():
            return {"mean_ic": 0.0, "ic_ir": 0.0, "ic_hit_rate": 0.0}

        # 构建因子组→权重→CS列映射
        factor_weights = cls._build_factor_weights(genome, cs_df.columns)
        if not factor_weights:
            return {"mean_ic": 0.0, "ic_ir": 0.0, "ic_hit_rate": 0.0}

        if label_col not in cs_df.columns:
            return {"mean_ic": 0.0, "ic_ir": 0.0, "ic_hit_rate": 0.0}

        # 计算每日IC
        dates = sorted(cs_df["date"].unique().to_list())
        daily_ics = []

        for date in dates:
            day = cs_df.filter(pl.col("date") == date)
            if day.is_empty():
                continue

            # Weighted factor score
            score_parts = []
            for col_name, weight in factor_weights.items():
                if col_name in day.columns:
                    score_parts.append(pl.col(col_name) * weight)

            if not score_parts:
                continue

            expr = score_parts[0]
            for part in score_parts[1:]:
                expr = expr + part

            day = day.with_columns(expr.alias("combined_score"))

            # Spearman IC = rank correlation
            valid = day.drop_nulls(subset=["combined_score", label_col])
            if len(valid) > 10:
                ic = valid.select(
                    pl.corr("combined_score", label_col, method="spearman").alias("ic")
                )["ic"][0]
                if ic is not None and not np.isnan(ic):
                    daily_ics.append(float(ic))

        if not daily_ics:
            return {"mean_ic": 0.0, "ic_ir": 0.0, "ic_hit_rate": 0.0}

        ic_arr = np.array(daily_ics)
        return {
            "mean_ic": float(np.mean(ic_arr)),
            "ic_ir": float(np.mean(ic_arr) / (np.std(ic_arr) + 1e-8)),
            "ic_hit_rate": float(np.mean(ic_arr > 0)),
        }

    @classmethod
    def _build_factor_weights(cls, genome: Genome, available_columns) -> Dict[str, float]:
        """构建CS列→权重的映射 (同PortfolioReplay)"""
        col_weights = {}
        available_set = set(available_columns)

        for group_name, gene in genome.factor_genome.factors.items():
            if not gene.enabled:
                continue
            sub_cols = FACTOR_GROUP_COLUMNS.get(group_name, [])
            if not sub_cols:
                continue
            valid_cols = [c for c in sub_cols if c in available_set]
            if not valid_cols:
                continue
            per_col_weight = gene.weight / len(valid_cols)
            for col in valid_cols:
                col_weights[col] = per_col_weight

        return col_weights
