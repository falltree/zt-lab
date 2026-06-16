import polars as pl
from typing import List, Dict
from utils.logger import AlphaLogger

logger = AlphaLogger('event_evaluator')


class EventEvaluator:
    """
    事件评估器 - 评估事件的质量

    评估维度：
    1. IC（预测能力）
    2. 触发频率（不能太少）
    3. 稳定性（跨时间周期）
    """

    def __init__(self):
        pass

    def evaluate(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        评估所有候选事件

        Args:
            df: 包含事件和label的数据

        Returns:
            事件评估结果DataFrame
        """
        event_cols = [c for c in df.columns if c.startswith("ev_")]

        if not event_cols:
            logger.warning("No events found to evaluate")
            return pl.DataFrame()

        logger.info(f"Evaluating {len(event_cols)} events...")

        results = []

        for col in event_cols:
            # === IC计算 ===
            ic_by_date = (
                df.group_by("date")
                .agg(pl.corr(col, "label").alias("ic"))
                .filter(pl.col("ic").is_not_nan())
            )

            if ic_by_date.height < 10:
                continue

            # === 统计指标 ===
            stats = ic_by_date.select([
                pl.mean("ic").alias("ic_mean"),
                pl.std("ic").alias("ic_std"),
                (pl.col("ic") > 0).mean().alias("pos_rate"),
                pl.count("ic").alias("n_dates")
            ])

            # === 触发次数 ===
            count = df.select(pl.sum(col)).item()

            # === 稳定性评估 ===
            # 计算IC的时间序列稳定性（标准差/均值的绝对值）
            stability = ic_by_date.select([
                (pl.col("ic").std() / (pl.col("ic").mean().abs() + 1e-8)).alias("ic_var_ratio")
            ])

            stats = stats.with_columns([
                pl.lit(col).alias("event"),
                pl.lit(count).alias("count"),
                stability["ic_var_ratio"]
            ])

            results.append(stats)

        if not results:
            logger.warning("No valid event evaluation results")
            return pl.DataFrame()

        res = pl.concat(results).with_columns([
            (pl.col("ic_mean") / (pl.col("ic_std") + 1e-8)).alias("ic_ir")
        ])

        logger.info(f"Evaluated {res.height} events")

        return res

    def get_top_events(self, df: pl.DataFrame, top_k: int = 20) -> pl.DataFrame:
        """获取Top K事件"""
        return df.sort("ic_mean", descending=True).head(top_k)

    def get_report(self, df: pl.DataFrame) -> str:
        """生成评估报告"""
        if df.is_empty():
            return "No events to report"

        lines = []
        lines.append("=" * 80)
        lines.append("Event Evaluation Report")
        lines.append("=" * 80)

        sorted_df = df.sort("ic_mean", descending=True)

        lines.append(f"\n📊 Events Evaluated: {df.height}")
        lines.append("-" * 80)
        lines.append(f"{'Event':<30} {'IC均值':>10} {'IC_IR':>10} {'正率':>10} {'触发次数':>12}")
        lines.append("-" * 80)

        for row in sorted_df.iter_rows(named=True):
            lines.append(
                f"{row['event']:<30} "
                f"{row['ic_mean']:>10.4f} "
                f"{row['ic_ir']:>10.4f} "
                f"{row['pos_rate']:>9.1%} "
                f"{row['count']:>12}"
            )

        return "\n".join(lines)
