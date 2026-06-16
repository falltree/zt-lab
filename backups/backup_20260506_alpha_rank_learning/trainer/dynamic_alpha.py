import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('dynamic_alpha')


class DynamicAlpha:
    """
    动态Alpha生成器

    功能：
    - 根据不同市场状态（regime）应用不同的因子权重
    - 生成动态alpha值

    使用Polars进行高效的向量化计算
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}

    def apply(self, df: pl.DataFrame, regime_weights: List[Dict[str, Any]], normalize: bool = True) -> pl.DataFrame:
        """
        根据regime应用动态权重生成alpha

        Args:
            df: 包含 date, symbol, regime, 因子列 的DataFrame
            regime_weights: RegimeLearner.fit() 返回的权重列表
            normalize: 是否对因子进行标准化（默认True，防止数量级差异）

        Returns:
            pl.DataFrame: 添加了 alpha_dyn 列的DataFrame
        """
        if 'regime' not in df.columns:
            logger.error("DataFrame must contain 'regime' column")
            return df

        if not regime_weights:
            logger.warning("No regime weights provided, using equal weights")
            regime_weights = self._get_equal_weights(df)

        weight_map = {
            r['regime']: r['weights']
            for r in regime_weights
        }

        if normalize:
            df = self._normalize_factors(df, weight_map)

        df = df.with_columns([
            self._build_dynamic_alpha_expr(df, weight_map).alias('alpha_dyn')
        ])

        return df

    def _normalize_factors(self, df: pl.DataFrame, weight_map: Dict[str, Dict[str, float]]) -> pl.DataFrame:
        """
        对因子进行z-score标准化，防止数量级差异导致的大因子主导问题

        Args:
            df: DataFrame
            weight_map: 权重映射

        Returns:
            pl.DataFrame: 添加了标准化因子列的DataFrame
        """
        all_factors = set()
        for weights in weight_map.values():
            all_factors.update(weights.keys())

        factor_cols = [f for f in all_factors if f in df.columns]

        norm_exprs = []
        for col in factor_cols:
            col_mean = pl.col(col).mean().over("date")
            col_std = pl.col(col).std().over("date")
            norm_exprs.append(
                ((pl.col(col) - col_mean) / (col_std + 1e-8)).fill_null(0).alias(f"{col}_norm")
            )

        if norm_exprs:
            df = df.with_columns(norm_exprs)
            logger.debug(f"Normalized {len(norm_exprs)} factors")

        return df

    def _build_dynamic_alpha_expr(self, df: pl.DataFrame, weight_map: Dict[str, Dict[str, float]]) -> pl.Expr:
        """
        构建动态alpha表达式

        Args:
            df: DataFrame
            weight_map: {regime: {factor: weight}}

        Returns:
            pl.Expr: 动态alpha表达式
        """
        regimes = list(weight_map.keys())
        if not regimes:
            return pl.lit(0.0)

        first_regime = regimes[0]
        first_weights = weight_map[first_regime]

        factor_exprs_first = []
        for col, weight in first_weights.items():
            norm_col = f"{col}_norm"
            if norm_col in df.columns and weight != 0:
                factor_exprs_first.append(pl.col(norm_col) * weight)
            elif col in df.columns and weight != 0:
                factor_exprs_first.append(pl.col(col) * weight)

        expr = pl.when(pl.col('regime') == first_regime).then(
            pl.sum_horizontal(factor_exprs_first) if factor_exprs_first else pl.lit(0.0)
        )

        for regime in regimes[1:]:
            weights = weight_map[regime]
            factor_exprs = []
            for col, weight in weights.items():
                norm_col = f"{col}_norm"
                if norm_col in df.columns and weight != 0:
                    factor_exprs.append(pl.col(norm_col) * weight)
                elif col in df.columns and weight != 0:
                    factor_exprs.append(pl.col(col) * weight)

            expr = expr.when(pl.col('regime') == regime).then(
                pl.sum_horizontal(factor_exprs) if factor_exprs else pl.lit(0.0)
            )

        return expr.otherwise(pl.lit(0.0))

    def _get_equal_weights(self, df: pl.DataFrame) -> List[Dict[str, Any]]:
        """
        当没有权重时，使用等权重

        Args:
            df: DataFrame

        Returns:
            List[Dict]: 等权重配置
        """
        factor_cols = [col for col in df.columns
                      if col not in ['date', 'symbol_index', 'symbol', 'stock_code',
                                    'close', 'open', 'high', 'low', 'volume', 'amount',
                                    'future_return', 'label', 'regime']]

        weights = {col: 1.0 / len(factor_cols) if factor_cols else 0.0 for col in factor_cols}

        return [
            {'regime': 'trend', 'weights': weights, 'ic_mean': 0.0},
            {'regime': 'range', 'weights': weights, 'ic_mean': 0.0},
            {'regime': 'high_vol', 'weights': weights, 'ic_mean': 0.0},
        ]

    def get_alpha_stats(self, df: pl.DataFrame) -> Dict[str, Any]:
        """
        获取alpha统计信息

        Args:
            df: 包含 alpha_dyn 列的DataFrame

        Returns:
            Dict: alpha统计信息
        """
        if 'alpha_dyn' not in df.columns:
            return {}

        stats = (
            df.group_by('date')
            .agg([
                pl.col('alpha_dyn').mean().alias('mean'),
                pl.col('alpha_dyn').std().alias('std'),
                pl.col('alpha_dyn').min().alias('min'),
                pl.col('alpha_dyn').max().alias('max'),
            ])
            .select([
                pl.col('mean').mean().alias('alpha_mean'),
                pl.col('std').mean().alias('alpha_std'),
                pl.col('min').min().alias('alpha_min'),
                pl.col('max').max().alias('alpha_max'),
            ])
        )

        return stats.to_dict(as_series=False)

    def compute_contribution(
        self,
        df: pl.DataFrame,
        weights: Dict[str, float],
        regime: str = 'trend'
    ) -> pl.DataFrame:
        """
        计算每个因子对alpha的贡献度

        Args:
            df: 包含标准化因子列的DataFrame
            weights: 因子权重字典
            regime: 当前市场状态

        Returns:
            pl.DataFrame: 包含每个因子贡献度的DataFrame
        """
        contrib_exprs = []
        for factor, weight in weights.items():
            norm_col = f"{factor}_norm"
            if norm_col in df.columns:
                contrib_exprs.append(
                    (pl.col(norm_col) * weight).alias(f"{factor}_contrib")
                )
            elif factor in df.columns:
                contrib_exprs.append(
                    (pl.col(factor) * weight).alias(f"{factor}_contrib")
                )

        if contrib_exprs:
            df = df.with_columns(contrib_exprs)

        contrib_cols = [c for c in df.columns if c.endswith('_contrib')]

        if not contrib_cols:
            return df

        contrib_df = df.select(['date', 'symbol_index', 'alpha_dyn'] + contrib_cols)

        contrib_summary = []
        for col in contrib_cols:
            factor_name = col.replace('_contrib', '')
            contrib_summary.append({
                'factor': factor_name,
                'mean_abs_contrib': contrib_df.select(pl.col(col).abs().mean()).item(),
                'total_contrib': contrib_df.select(pl.col(col).sum()).item(),
                'positive_ratio': contrib_df.filter(pl.col(col) > 0).len() / len(contrib_df)
            })

        summary_df = pl.DataFrame(contrib_summary).sort('mean_abs_contrib', descending=True)

        logger.info(f"\n📊 {regime} 因子贡献度：")
        for row in summary_df.head(10).iter_rows(named=True):
            logger.info(f"  {row['factor']}: |贡献|={row['mean_abs_contrib']:.4f}, 正贡献率={row['positive_ratio']:.1%}")

        return df

    def get_top_contributors(
        self,
        df: pl.DataFrame,
        symbol_index: int,
        date: str,
        top_n: int = 5
    ) -> Dict[str, float]:
        """
        获取某只股票在某日的top贡献因子

        Args:
            df: 包含贡献度列的DataFrame
            symbol_index: 股票索引
            date: 日期
            top_n: 返回前N个贡献因子

        Returns:
            Dict: {因子名: 贡献值}
        """
        contrib_cols = [c for c in df.columns if c.endswith('_contrib')]

        if not contrib_cols:
            return {}

        row = df.filter(
            (pl.col('symbol_index') == symbol_index) &
            (pl.col('date') == date)
        )

        if row.is_empty():
            return {}

        contributions = {}
        for col in contrib_cols:
            factor_name = col.replace('_contrib', '')
            value = row.select(pl.col(col)).item()
            contributions[factor_name] = value

        sorted_contrib = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)

        return dict(sorted_contrib[:top_n])

    def get_factor_weight_summary(
        self,
        weights: Dict[str, float]
    ) -> str:
        """
        获取权重摘要报告

        Args:
            weights: 权重字典

        Returns:
            str: 格式化报告
        """
        if not weights:
            return "无有效权重"

        lines = []
        lines.append("=" * 60)
        lines.append("因子权重摘要")
        lines.append("=" * 60)

        sorted_weights = sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True)

        total_abs = sum(abs(w) for w in weights.values())

        lines.append(f"\n总共 {len(weights)} 个因子")
        lines.append(f"权重绝对值和: {total_abs:.4f}")
        lines.append(f"\n📊 Top 10 因子权重：")
        lines.append("-" * 60)

        for i, (factor, weight) in enumerate(sorted_weights[:10]):
            pct = abs(weight) / total_abs * 100 if total_abs > 0 else 0
            sign = "+" if weight >= 0 else "-"
            lines.append(f"  {i+1:2}. {factor:<20} {sign}{abs(weight):.4f} ({pct:.1f}%)")

        return "\n".join(lines)