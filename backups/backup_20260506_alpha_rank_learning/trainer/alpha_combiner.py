import polars as pl
import numpy as np
from typing import List, Dict, Tuple
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_combiner')


class AlphaCombiner:
    """
    Alpha组合优化器（工业级优化版）

    核心优化：
    1. 更严格相关性阈值：max_corr = 0.5（原0.7）
    2. 组合前标准化Alpha（消除量纲差异）
    3. 限制组合数量：top_k = 30
    """

    def __init__(self, max_corr=0.5, top_k=30, min_ic_ir=0.1):
        self.max_corr = max_corr
        self.top_k = top_k
        self.min_ic_ir = min_ic_ir

    def select_alpha(self, ic_df: pl.DataFrame) -> pl.DataFrame:
        """选Alpha：按IC_IR排序"""
        logger.info(f"Selecting top {self.top_k} alphas...")

        selected = (
            ic_df.filter(pl.col("ic_ir") > self.min_ic_ir)
                 .sort("ic_ir", descending=True)
                 .head(self.top_k)
        )

        logger.info(f"Selected {selected.height} alphas")
        return selected

    def normalize_alpha(self, df: pl.DataFrame, cols: List[str]) -> pl.DataFrame:
        """
        标准化Alpha（组合前必须做）

        按日期截面标准化，消除量纲差异

        Args:
            df: 数据
            cols: Alpha列名

        Returns:
            添加了标准化列的DataFrame
        """
        logger.info(f"Normalizing {len(cols)} alphas...")

        normalized_exprs = []
        for col in cols:
            if col in df.columns:
                normalized_exprs.append(
                    (
                        (pl.col(col) - pl.mean(col).over("date"))
                        / (pl.std(col).over("date") + 1e-8)
                    ).alias(f"{col}_norm")
                )

        df = df.with_columns(normalized_exprs)

        norm_cols = [f"{c}_norm" for c in cols if c in df.columns]
        logger.info(f"Normalized {len(norm_cols)} alphas")

        return df, norm_cols

    def compute_corr(self, df: pl.DataFrame, cols: List[str]) -> np.ndarray:
        """计算相关性矩阵"""
        logger.info(f"Computing correlation matrix for {len(cols)} alphas...")

        normalized_exprs = []
        for col in cols:
            normalized_exprs.append(
                (pl.col(col) - pl.col(col).mean()) / (pl.col(col).std() + 1e-8)
            )

        normalized_df = df.select(normalized_exprs)
        mat = normalized_df.to_numpy()
        corr = np.corrcoef(mat, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)

        return corr

    def prune(self, cols: List[str], corr: np.ndarray) -> List[str]:
        """去相关：去掉高度相关的Alpha"""
        logger.info(f"Pruning alphas (max corr: {self.max_corr})...")

        selected = []

        for i, col in enumerate(cols):
            keep = True

            for j, sel in enumerate(selected):
                idx_j = cols.index(sel)

                if abs(corr[i, idx_j]) > self.max_corr:
                    keep = False
                    break

            if keep:
                selected.append(col)

        logger.info(f"After pruning: {len(selected)} alphas kept")

        return selected

    def compute_weights(self, ic_df: pl.DataFrame, selected_cols: List[str]) -> pl.DataFrame:
        """计算权重：按IC_IR分配"""
        logger.info(f"Computing weights for {len(selected_cols)} alphas...")

        sub = ic_df.filter(pl.col("alpha").is_in(selected_cols))

        weights = sub.select(["alpha", "ic_ir", "ic_mean", "pos_rate"])

        weights = weights.with_columns([
            (pl.col("ic_ir") / pl.col("ic_ir").sum()).alias("weight")
        ])

        logger.info(f"Weights computed: {weights.height} alphas")

        return weights

    def combine(self, df: pl.DataFrame, weights: pl.DataFrame) -> Tuple[pl.DataFrame, Dict[str, float]]:
        """生成组合Alpha"""
        logger.info(f"Combining {weights.height} alphas...")

        weight_map = dict(zip(
            weights["alpha"].to_list(),
            weights["weight"].to_list()
        ))

        exprs = []
        for col, w in weight_map.items():
            col_norm = f"{col}_norm"
            if col_norm in df.columns:
                exprs.append(pl.col(col_norm) * w)
            else:
                exprs.append(pl.col(col) * w)

        df = df.with_columns([
            pl.sum_horizontal(exprs).alias("alpha_combo")
        ])

        logger.info("Alpha combined successfully")

        return df, weight_map

    def get_weight_report(self, weights: pl.DataFrame) -> str:
        """生成权重报告"""
        lines = []
        lines.append("=" * 80)
        lines.append("Alpha Combination Weight Report")
        lines.append("=" * 80)

        sorted_weights = weights.sort("weight", descending=True)

        lines.append(f"\n📊 Alpha权重（共{weights.height}个）：")
        lines.append("-" * 80)
        lines.append(f"{'Alpha':<40} {'权重':>10} {'IC_IR':>10} {'IC均值':>10} {'正率':>10}")
        lines.append("-" * 80)

        for row in sorted_weights.iter_rows(named=True):
            lines.append(
                f"{row['alpha']:<40} "
                f"{row['weight']:>10.4f} "
                f"{row['ic_ir']:>10.4f} "
                f"{row['ic_mean']:>10.4f} "
                f"{row['pos_rate']:>9.1%}"
            )

        return "\n".join(lines)

    def execute(self, df: pl.DataFrame, ic_df: pl.DataFrame) -> Tuple[pl.DataFrame, pl.DataFrame, Dict[str, float]]:
        """
        完整执行流程（优化版）

        1. 选Alpha
        2. 标准化Alpha
        3. 计算相关性
        4. 去相关
        5. 计算权重
        6. 组合Alpha
        """
        # 1. 选Alpha
        selected = self.select_alpha(ic_df)
        cols = selected["alpha"].to_list()

        # 2. 标准化Alpha（关键步骤）
        df, norm_cols = self.normalize_alpha(df, cols)

        # 3. 用标准化列计算相关性
        corr = self.compute_corr(df, norm_cols)

        # 4. 去相关
        final_cols = self.prune(norm_cols, corr)

        # 5. 权重计算
        original_cols = [c.replace('_norm', '') for c in final_cols]
        weights = self.compute_weights(ic_df, original_cols)

        # 6. 组合Alpha
        df, weight_map = self.combine(df, weights)

        logger.info(f"\n{self.get_weight_report(weights)}")

        return df, weights, weight_map
