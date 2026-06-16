import polars as pl
from typing import Dict, List
from utils.logger import AlphaLogger

logger = AlphaLogger('ic_engine_v4')


class ICEngineV4:
    """
    Rank IC计算引擎 - 比普通IC更强壮
    
    核心特性：
    - Rank IC代替普通IC（鲁棒性提升）
    - 横截面标准化（必须）
    - 分Regime计算IC
    - 全Polars向量化
    """

    def __init__(self, use_rank_ic: bool = True):
        self.use_rank_ic = use_rank_ic

    def compute_single_ic(self, df: pl.DataFrame, alpha_col: str, label_col: str = "label") -> pl.DataFrame:
        """
        计算单个Alpha的IC（支持Rank IC）

        Args:
            df: 包含Alpha和Label的DataFrame
            alpha_col: Alpha列名
            label_col: Label列名

        Returns:
            包含IC统计的DataFrame
        """
        # 1. 横截面标准化（必须）
        df = df.with_columns([
            (
                (pl.col(alpha_col) - pl.mean(alpha_col).over("date")) /
                (pl.std(alpha_col).over("date") + 1e-8)
            ).alias(f"{alpha_col}_normalized")
        ])

        # 2. 计算每日IC
        alpha_norm = f"{alpha_col}_normalized"

        if self.use_rank_ic:
            # Rank IC：先排名，再计算相关系数
            ic_by_date = df.group_by("date").agg(
                pl.corr(
                    pl.col(alpha_norm).rank("dense").over("date"),
                    pl.col(label_col).rank("dense").over("date")
                ).alias("ic")
            ).filter(pl.col("ic").is_not_nan())
        else:
            # 普通IC
            ic_by_date = df.group_by("date").agg(
                pl.corr(pl.col(alpha_norm), pl.col(label_col)).alias("ic")
            ).filter(pl.col("ic").is_not_nan())

        # 3. 统计IC指标
        if ic_by_date.height == 0:
            return pl.DataFrame([{
                "alpha": alpha_col,
                "ic_mean": 0.0,
                "ic_std": 0.0,
                "ic_ir": 0.0,
                "pos_rate": 0.0,
                "n_dates": 0
            }])

        ic_mean = ic_by_date.select(pl.col("ic").mean()).item()
        ic_std = ic_by_date.select(pl.col("ic").std()).item()
        pos_rate = ic_by_date.select((pl.col("ic") > 0).mean()).item()

        return pl.DataFrame([{
            "alpha": alpha_col,
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "ic_ir": ic_mean / (ic_std + 1e-8),
            "pos_rate": pos_rate,
            "n_dates": ic_by_date.height
        }])

    def compute(self, df: pl.DataFrame, alpha_cols: List[str]) -> pl.DataFrame:
        """
        批量计算Alpha的IC（支持Rank IC）

        Args:
            df: 包含Alpha和Label的DataFrame
            alpha_cols: Alpha列名列表

        Returns:
            IC统计DataFrame
        """
        logger.info(f"Computing {'Rank ' if self.use_rank_ic else ''}IC for {len(alpha_cols)} alphas...")

        if len(alpha_cols) == 0:
            return pl.DataFrame()

        # 1. 先对所有Alpha做横截面标准化
        normalize_exprs = []
        for col in alpha_cols:
            normalize_exprs.append(
                (
                    (pl.col(col) - pl.mean(col).over("date")) /
                    (pl.std(col).over("date") + 1e-8)
                ).alias(f"{col}_normalized")
            )

        df = df.with_columns(normalize_exprs)

        # 2. 计算每日IC矩阵（避免Python循环）
        if self.use_rank_ic:
            # 先对每个股票做排名
            rank_exprs = []
            for col in alpha_cols:
                rank_exprs.append(pl.col(f"{col}_normalized").rank("dense").over("date").alias(f"{col}_rank"))

            rank_exprs.append(pl.col("label").rank("dense").over("date").alias("label_rank"))

            df_ranked = df.with_columns(rank_exprs)

            # 计算所有Alpha与Label的Rank IC
            results = []
            for col in alpha_cols:
                ic_by_date = df_ranked.group_by("date").agg(
                    pl.corr(f"{col}_rank", "label_rank").alias("ic")
                ).filter(pl.col("ic").is_not_nan())

                if ic_by_date.height > 0:
                    ic_mean = ic_by_date.select(pl.col("ic").mean()).item()
                    ic_std = ic_by_date.select(pl.col("ic").std()).item()
                    pos_rate = ic_by_date.select((pl.col("ic") > 0).mean()).item()
                    results.append({
                        "alpha": col,
                        "ic_mean": ic_mean,
                        "ic_std": ic_std,
                        "ic_ir": ic_mean / (ic_std + 1e-8),
                        "pos_rate": pos_rate,
                        "n_dates": ic_by_date.height
                    })
        else:
            # 普通IC
            results = []
            for col in alpha_cols:
                ic_by_date = df.group_by("date").agg(
                    pl.corr(f"{col}_normalized", "label").alias("ic")
                ).filter(pl.col("ic").is_not_nan())

                if ic_by_date.height > 0:
                    ic_mean = ic_by_date.select(pl.col("ic").mean()).item()
                    ic_std = ic_by_date.select(pl.col("ic").std()).item()
                    pos_rate = ic_by_date.select((pl.col("ic") > 0).mean()).item()
                    results.append({
                        "alpha": col,
                        "ic_mean": ic_mean,
                        "ic_std": ic_std,
                        "ic_ir": ic_mean / (ic_std + 1e-8),
                        "pos_rate": pos_rate,
                        "n_dates": ic_by_date.height
                    })

        result_df = pl.DataFrame(results) if results else pl.DataFrame()
        logger.info(f"Computed IC for {result_df.height} alphas")

        return result_df

    def compute_by_regime(self, df: pl.DataFrame, regime_df: pl.DataFrame, alpha_cols: List[str]) -> pl.DataFrame:
        """
        分Regime计算IC

        Args:
            df: 包含Alpha和Label的DataFrame
            regime_df: 包含Regime的DataFrame
            alpha_cols: Alpha列名列表

        Returns:
            分Regime的IC统计DataFrame
        """
        logger.info(f"Computing {'Rank ' if self.use_rank_ic else ''}IC by regime...")

        df_with_regime = df.join(regime_df, on="date")

        results = []
        for col in alpha_cols:
            df = df_with_regime.select(["date", col, "label", "regime"]).drop_nulls()

            for regime in df["regime"].unique().to_list():
                regime_data = df.filter(pl.col("regime") == regime)

                if regime_data.height == 0:
                    continue

                # 横截面标准化
                regime_data = regime_data.with_columns([
                    (
                        (pl.col(col) - pl.mean(col).over("date")) /
                        (pl.std(col).over("date") + 1e-8)
                    ).alias("alpha_norm")
                ])

                if self.use_rank_ic:
                    ic_by_date = regime_data.group_by("date").agg(
                        pl.corr(
                            pl.col("alpha_norm").rank("dense").over("date"),
                            pl.col("label").rank("dense").over("date")
                        ).alias("ic")
                    ).filter(pl.col("ic").is_not_nan())
                else:
                    ic_by_date = regime_data.group_by("date").agg(
                        pl.corr("alpha_norm", "label").alias("ic")
                    ).filter(pl.col("ic").is_not_nan())

                if ic_by_date.height > 0:
                    ic_mean = ic_by_date.select(pl.col("ic").mean()).item()
                    ic_std = ic_by_date.select(pl.col("ic").std()).item()
                    pos_rate = ic_by_date.select((pl.col("ic") > 0).mean()).item()
                    results.append({
                        "alpha": col,
                        "regime": regime,
                        "ic_mean": ic_mean,
                        "ic_std": ic_std,
                        "ic_ir": ic_mean / (ic_std + 1e-8),
                        "pos_rate": pos_rate,
                        "n_dates": ic_by_date.height
                    })

        result_df = pl.DataFrame(results) if results else pl.DataFrame()
        return result_df

    def get_report(self, ic_df: pl.DataFrame, top_k: int = 10) -> str:
        """
        生成IC报告

        Args:
            ic_df: IC统计DataFrame
            top_k: 显示前K个Alpha

        Returns:
            IC报告字符串
        """
        if ic_df.is_empty():
            return "No IC data to report"

        lines = []
        lines.append("=" * 80)
        lines.append(f"{'Rank ' if self.use_rank_ic else ''}IC Engine Report")
        lines.append("=" * 80)

        # 整体统计
        avg_ic = ic_df.select(pl.col("ic_mean").mean()).item()
        avg_ir = ic_df.select(pl.col("ic_ir").mean()).item()
        avg_pos_rate = ic_df.select(pl.col("pos_rate").mean()).item()

        lines.append(f"\n📊 整体统计:")
        lines.append(f"  - 平均IC: {avg_ic:.4f}")
        lines.append(f"  - 平均IC_IR: {avg_ir:.4f}")
        lines.append(f"  - 平均正IC率: {avg_pos_rate:.1%}")

        # Top K
        top_df = ic_df.sort("ic_mean", descending=True).head(top_k)

        lines.append(f"\n🏆 Top {top_k} Alphas:")
        lines.append("-" * 80)
        lines.append(f"{'Alpha':<35} {'IC_Mean':>10} {'IC_IR':>10} {'Pos_Rate':>10}")
        lines.append("-" * 80)

        for row in top_df.iter_rows(named=True):
            lines.append(
                f"{row['alpha']:<35} "
                f"{row['ic_mean']:>10.4f} "
                f"{row['ic_ir']:>10.4f} "
                f"{row['pos_rate']:>9.1%}"
            )

        return "\n".join(lines)
