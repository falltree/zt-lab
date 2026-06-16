import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('ic_engine_matrix')


class ICEngineMatrix:
    """
    矩阵级并行IC计算引擎 - 真正的一次性列式计算

    核心特性：
    - 真正的无Python循环实现
    - 全部使用Polars表达式构建计算图
    - 一次性计算所有Alpha的IC统计

    关键优化：
    > 使用Polars表达式API实现真正的矩阵级并行
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.alpha_prefix = "a_"

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        一次性计算所有Alpha的IC（真正无循环）

        Args:
            df: 包含Alpha列和label的DataFrame

        Returns:
            pl.DataFrame: 每个Alpha的IC统计
        """
        alpha_cols = [c for c in df.columns if c.startswith(self.alpha_prefix)]
        
        if not alpha_cols:
            logger.warning("No alpha columns found")
            return pl.DataFrame()

        logger.info(f"Computing IC for {len(alpha_cols)} alphas...")

        if 'label' not in df.columns:
            if 'future_return' in df.columns:
                df = df.with_columns([pl.col('future_return').alias('label')])
            else:
                logger.error("No label column found")
                return pl.DataFrame()

        # 真正的矩阵级并行IC计算
        # 1. 按日期分组，一次性计算所有alpha列的IC
        ic_by_date_expr = []
        for col in alpha_cols:
            ic_by_date_expr.append(pl.corr(col, 'label').alias(f'ic_{col}'))

        # 一次性分组计算所有IC
        ic_by_date = df.group_by('date').agg(ic_by_date_expr)

        # 2. 将宽格式转换为长格式
        # 使用melt一次性展开所有IC列
        ic_long = ic_by_date.melt(
            id_vars=['date'],
            variable_name='alpha',
            value_name='ic'
        ).with_columns([
            pl.col('alpha').str.replace(r'^ic_', '')  # 移除前缀
        ]).filter(pl.col('ic').is_not_nan())

        # 3. 一次性计算所有Alpha的统计量
        result_df = ic_long.group_by('alpha').agg([
            pl.col('ic').mean().alias('ic_mean'),
            pl.col('ic').std().alias('ic_std'),
            (pl.col('ic') > 0).mean().alias('pos_rate'),
            pl.col('ic').count().alias('n_days')
        ])
        
        # 先计算ic_ir
        result_df = result_df.with_columns([
            (pl.col('ic_mean') / (pl.col('ic_std') + 1e-8)).alias('ic_ir')
        ])
        
        # 再添加评估列（可以引用刚创建的ic_ir）
        result_df = result_df.with_columns([
            pl.when((pl.col('ic_mean') > 0.02) & (pl.col('ic_ir') > 0.5))
              .then(pl.lit('✅ 优质'))
            .when(pl.col('ic_mean') > 0.01)
              .then(pl.lit('⚠️ 待观察'))
            .otherwise(pl.lit('❌ 较差'))
            .alias('evaluation')
        ]).filter(pl.col('n_days') >= 10)

        logger.info(f"IC computation completed. Found {result_df.height} valid alphas.")

        return result_df.sort('ic_ir', descending=True)

    def compute_with_decay(self, df: pl.DataFrame, lags: List[int] = None) -> pl.DataFrame:
        """
        计算IC衰减（滞后分析）- 向量化实现

        Args:
            df: DataFrame
            lags: 滞后天数列表

        Returns:
            DataFrame: IC衰减分析结果
        """
        if lags is None:
            lags = [1, 3, 5, 10, 20]

        alpha_cols = [c for c in df.columns if c.startswith(self.alpha_prefix)][:20]
        
        if not alpha_cols:
            return pl.DataFrame()

        if 'label' not in df.columns:
            if 'future_return' in df.columns:
                df = df.with_columns([pl.col('future_return').alias('label')])
            else:
                return pl.DataFrame()

        results = []
        
        for lag in lags:
            shifted_exprs = [pl.col(col).shift(lag).alias(f'{col}_shifted') for col in alpha_cols]
            df_shifted = df.with_columns(shifted_exprs)
            
            ic_exprs = [pl.corr(f'{col}_shifted', 'label').alias(f'ic_{col}') for col in alpha_cols]
            ic_by_date = df_shifted.group_by('date').agg(ic_exprs)
            
            ic_long = ic_by_date.melt(
                id_vars=['date'],
                variable_name='alpha',
                value_name='ic'
            ).with_columns([
                pl.col('alpha').str.replace(r'^ic_', ''),
                pl.lit(lag).alias('lag')
            ]).filter(pl.col('ic').is_not_nan())
            
            stats = ic_long.group_by(['alpha', 'lag']).agg([
                pl.col('ic').mean().alias('ic_mean')
            ])
            
            results.append(stats)

        return pl.concat(results)

    def get_top_alphas(self, df: pl.DataFrame, top_k: int = 20) -> pl.DataFrame:
        """获取Top K Alpha"""
        ic_df = self.compute(df)
        return ic_df.sort('ic_ir', descending=True).head(top_k)

    def get_report(self, df: pl.DataFrame = None, ic_df: pl.DataFrame = None) -> str:
        """生成IC分析报告"""
        # 如果提供了ic_df就直接使用，否则重新计算
        if ic_df is None:
            if df is None:
                return "No data provided"
            ic_df = self.compute(df)

        if ic_df.is_empty():
            return "No valid alpha found"

        lines = []
        lines.append("=" * 80)
        lines.append("IC Engine Matrix Report")
        lines.append("=" * 80)

        top_df = ic_df.head(10)

        lines.append(f"\n📊 Top 10 Alpha（按IC_IR排序）：")
        lines.append("-" * 80)
        lines.append(f"{'Alpha':<35} {'IC均值':>10} {'IC_IR':>10} {'正率':>10} {'评估':>10}")
        lines.append("-" * 80)

        for row in top_df.iter_rows(named=True):
            lines.append(
                f"{row['alpha']:<35} "
                f"{row['ic_mean']:>10.4f} "
                f"{row['ic_ir']:>10.4f} "
                f"{row['pos_rate']:>10.1%} "
                f"{row['evaluation']:>10}"
            )

        good_count = ic_df.filter(pl.col('evaluation') == '✅ 优质').height
        total_count = ic_df.height

        lines.append(f"\n📈 统计摘要：")
        lines.append(f"  - 有效Alpha数: {total_count}")
        lines.append(f"  - 优质Alpha数: {good_count} ({good_count/total_count:.1%})")

        return "\n".join(lines)