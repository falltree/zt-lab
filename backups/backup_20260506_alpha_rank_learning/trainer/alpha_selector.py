import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_selector')


class AlphaSelector:
    """
    Alpha选择器 - 去重 + 稳定性筛选

    核心功能：
    - 按IC_IR排序选择Top K
    - 相关性去重（避免冗余）
    - 稳定性优先选择

    选择策略：
    1. 按IC_IR排序
    2. 去重（相关性高的保留IC_IR最高的）
    3. 选择最终Top K
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.max_corr = 0.8

    def select(self, ic_df: pl.DataFrame, top_k: int = 20) -> pl.DataFrame:
        """
        选择最优Alpha

        Args:
            ic_df: IC统计DataFrame
            top_k: 选择数量

        Returns:
            pl.DataFrame: 选中的Alpha
        """
        if ic_df.is_empty():
            return ic_df

        logger.info(f"Selecting top {top_k} alphas from {ic_df.height} candidates...")

        sorted_df = ic_df.sort('ic_ir', descending=True)
        selected = sorted_df.head(top_k)

        logger.info(f"Selected {selected.height} alphas")

        return selected

    def select_with_deduplication(self, df: pl.DataFrame, ic_df: pl.DataFrame, top_k: int = 20) -> pl.DataFrame:
        """
        选择最优Alpha（带去重）- 向量化实现

        Args:
            df: 原始数据（用于计算相关性）
            ic_df: IC统计DataFrame
            top_k: 选择数量

        Returns:
            pl.DataFrame: 去重后的Alpha
        """
        if ic_df.is_empty():
            return ic_df

        alpha_list = ic_df.sort('ic_ir', descending=True)['alpha'].to_list()
        
        if not alpha_list:
            return pl.DataFrame()

        selected = []
        selected_names = set()

        for alpha in alpha_list:
            if alpha in selected_names:
                continue

            is_redundant = False
            for selected_alpha in selected:
                if selected_alpha in df.columns and alpha in df.columns:
                    corr = df.select(pl.corr(selected_alpha, alpha)).item()
                    if abs(corr) > self.max_corr:
                        is_redundant = True
                        break

            if not is_redundant:
                selected.append(alpha)
                selected_names.add(alpha)

                if len(selected) >= top_k:
                    break

        result = ic_df.filter(pl.col('alpha').is_in(selected))

        logger.info(f"Selected {result.height} unique alphas after deduplication")

        return result

    def select_stable(self, ic_df: pl.DataFrame, min_stability: float = 0.8, top_k: int = 20) -> pl.DataFrame:
        """
        选择稳定的Alpha

        Args:
            ic_df: IC统计DataFrame（需包含stability_score列）
            min_stability: 最小稳定性得分
            top_k: 选择数量

        Returns:
            pl.DataFrame: 稳定的Alpha
        """
        if ic_df.is_empty():
            return ic_df

        if 'stability_score' in ic_df.columns:
            filtered = ic_df.filter(
                (pl.col('stability_score') >= min_stability) &
                (pl.col('ic_mean') > 0)
            )
        else:
            filtered = ic_df.filter(pl.col('ic_mean') > 0)

        return filtered.sort('ic_ir', descending=True).head(top_k)

    def select_optimal_set(self, df: pl.DataFrame, ic_df: pl.DataFrame, top_k: int = 20, diversity_weight: float = 0.3) -> pl.DataFrame:
        """
        选择最优Alpha集合（考虑多样性）

        Args:
            df: 原始数据
            ic_df: IC统计DataFrame
            top_k: 选择数量
            diversity_weight: 多样性权重（0-1）

        Returns:
            pl.DataFrame: 优化后的Alpha集合
        """
        if ic_df.is_empty():
            return ic_df

        sorted_by_ir = ic_df.sort('ic_ir', descending=True).head(top_k * 2)
        alpha_list = sorted_by_ir['alpha'].to_list()

        if len(alpha_list) == 0:
            return pl.DataFrame()

        selected = [alpha_list[0]]
        selected_names = {alpha_list[0]}

        for alpha in alpha_list[1:]:
            if alpha in selected_names:
                continue

            avg_corr = 0.0
            count = 0
            for s_alpha in selected:
                if s_alpha in df.columns and alpha in df.columns:
                    corr = abs(df.select(pl.corr(s_alpha, alpha)).item())
                    avg_corr += corr
                    count += 1

            if count > 0:
                avg_corr /= count

            diversity_score = (1 - avg_corr) * diversity_weight

            alpha_ir = ic_df.filter(pl.col('alpha') == alpha).select('ic_ir').item()
            base_score = ic_df.filter(pl.col('alpha') == selected[0]).select('ic_ir').item()
            
            combined_score = (alpha_ir / base_score) * (1 - diversity_weight) + diversity_score

            if len(selected) < top_k:
                selected.append(alpha)
                selected_names.add(alpha)
            else:
                worst_idx = -1
                worst_score = float('inf')
                for i, s_alpha in enumerate(selected):
                    s_avg_corr = 0.0
                    s_count = 0
                    for other in selected:
                        if s_alpha != other and s_alpha in df.columns and other in df.columns:
                            s_avg_corr += abs(df.select(pl.corr(s_alpha, other)).item())
                            s_count += 1
                    if s_count > 0:
                        s_avg_corr /= s_count
                    s_diversity = (1 - s_avg_corr) * diversity_weight
                    s_ir = ic_df.filter(pl.col('alpha') == s_alpha).select('ic_ir').item()
                    s_score = (s_ir / base_score) * (1 - diversity_weight) + s_diversity
                    
                    if s_score < worst_score:
                        worst_score = s_score
                        worst_idx = i

                if worst_idx >= 0 and combined_score > worst_score:
                    del selected[worst_idx]
                    selected.append(alpha)
                    selected_names.remove(selected[worst_idx] if worst_idx < len(selected) else list(selected_names)[0])
                    selected_names.add(alpha)

        result = ic_df.filter(pl.col('alpha').is_in(selected))
        
        logger.info(f"Selected {result.height} diverse alphas")

        return result

    def get_selection_report(self, ic_df: pl.DataFrame) -> str:
        """生成选择报告"""
        if ic_df.is_empty():
            return "No alpha selected"

        lines = []
        lines.append("=" * 80)
        lines.append("Alpha Selection Report")
        lines.append("=" * 80)

        lines.append(f"\n📊 选中Alpha：")
        lines.append("-" * 80)
        lines.append(f"{'排名':>4} {'Alpha':<35} {'IC均值':>10} {'IC_IR':>10} {'正率':>10}")
        lines.append("-" * 80)

        for i, row in enumerate(ic_df.iter_rows(named=True), 1):
            lines.append(
                f"{i:>4} {row['alpha']:<35} "
                f"{row['ic_mean']:>10.4f} "
                f"{row['ic_ir']:>10.4f} "
                f"{row['pos_rate']:>10.1%}"
            )
            if i >= 10:
                break

        avg_ic = ic_df.select(pl.col('ic_mean').mean()).item()
        avg_ir = ic_df.select(pl.col('ic_ir').mean()).item()

        lines.append(f"\n📈 统计摘要：")
        lines.append(f"  - 选中Alpha数: {ic_df.height}")
        lines.append(f"  - 平均IC均值: {avg_ic:.4f}")
        lines.append(f"  - 平均IC_IR: {avg_ir:.4f}")

        return "\n".join(lines)