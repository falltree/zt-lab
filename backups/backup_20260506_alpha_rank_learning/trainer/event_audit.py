import polars as pl
from typing import List, Dict, Any, Optional
from utils.logger import AlphaLogger

logger = AlphaLogger('event_audit')


class EventAudit:
    """
    事件审计器 - 在生成Alpha前先筛选有效事件

    核心功能：
    - 计算每个事件的IC统计
    - 过滤掉无效/反向事件
    - 只保留有效事件用于Alpha生成

    过滤标准：
    - IC均值 > 0.003
    - 正IC率 > 52%
    """

    def __init__(self, min_ic_mean: float = 0.003, min_pos_rate: float = 0.52):
        self.min_ic_mean = min_ic_mean
        self.min_pos_rate = min_pos_rate

    def evaluate_events(self, df: pl.DataFrame, event_cols: List[str]) -> pl.DataFrame:
        """
        评估所有事件的IC表现

        Args:
            df: 数据
            event_cols: 事件列名列表

        Returns:
            pl.DataFrame: 每个事件的IC统计
        """
        logger.info(f"Evaluating {len(event_cols)} events...")

        df_work = df

        if 'label' not in df_work.columns:
            if 'future_return' in df_work.columns:
                df_work = df_work.with_columns([pl.col('future_return').alias('label')])
            elif 'close' in df_work.columns:
                df_work = df_work.with_columns([
                    (pl.col('close').shift(-20) / pl.col('close') - 1.0)
                    .over('symbol_index')
                    .alias('label')
                ])

        results = []
        for col in event_cols:
            ic_by_date = (
                df_work.group_by('date')
                .agg(pl.corr(col, 'label').alias('ic'))
                .filter(pl.col('ic').is_not_nan())
            )

            if ic_by_date.height < 10:
                continue

            stats = ic_by_date.select([
                pl.col('ic').mean().alias('ic_mean'),
                pl.col('ic').std().alias('ic_std'),
                (pl.col('ic') > 0).mean().alias('pos_rate'),
                pl.col('ic').count().alias('n_days')
            ]).with_columns([
                pl.lit(col).alias('event')
            ])

            results.append(stats)

        if not results:
            logger.warning("No valid event IC computed")
            return pl.DataFrame()

        res = pl.concat(results)

        logger.info(f"Evaluated {res.height} events")

        return res

    def filter_events(self, df: pl.DataFrame, event_cols: List[str]) -> Dict[str, Any]:
        """
        评估并过滤事件

        Args:
            df: 数据
            event_cols: 事件列名列表

        Returns:
            Dict: 包含有效事件列表和评估结果
        """
        ic_df = self.evaluate_events(df, event_cols)

        if ic_df.is_empty():
            logger.warning("No events passed evaluation")
            return {
                'valid_events': event_cols,
                'all_events': event_cols,
                'ic_stats': ic_df
            }

        filtered = ic_df.filter(
            (pl.col('ic_mean') > self.min_ic_mean) &
            (pl.col('pos_rate') > self.min_pos_rate)
        )

        valid_events = filtered['event'].to_list()
        invalid_events = [e for e in event_cols if e not in valid_events]

        logger.info(f"\n📊 Event Audit Results:")
        logger.info(f"  Total Events: {len(event_cols)}")
        logger.info(f"  Valid Events: {len(valid_events)}")
        logger.info(f"  Filtered Events: {len(invalid_events)}")

        if valid_events:
            top_event = filtered.sort('ic_mean', descending=True).head(1)['event'].item()
            top_ic = filtered.sort('ic_mean', descending=True).head(1)['ic_mean'].item()
            logger.info(f"  Top Event: {top_event} (IC: {top_ic:.4f})")

        return {
            'valid_events': valid_events,
            'invalid_events': invalid_events,
            'ic_stats': ic_df
        }

    def get_event_report(self, ic_df: pl.DataFrame) -> str:
        """生成事件评估报告"""
        if ic_df.is_empty():
            return "No events to report"

        lines = []
        lines.append("=" * 80)
        lines.append("Event Audit Report")
        lines.append("=" * 80)

        sorted_df = ic_df.sort('ic_mean', descending=True)

        lines.append(f"\n📊 All Events (sorted by IC Mean):")
        lines.append("-" * 80)
        lines.append(f"{'Event':<35} {'IC均值':>10} {'IC标准差':>10} {'正率':>10} {'评估':>10}")
        lines.append("-" * 80)

        for row in sorted_df.iter_rows(named=True):
            valid = "✅" if row['ic_mean'] > self.min_ic_mean and row['pos_rate'] > self.min_pos_rate else "❌"
            lines.append(
                f"{row['event']:<35} "
                f"{row['ic_mean']:>10.4f} "
                f"{row['ic_std']:>10.4f} "
                f"{row['pos_rate']:>9.1%} "
                f"{valid:>10}"
            )

        lines.append("-" * 80)
        lines.append(f"Filter: IC_mean > {self.min_ic_mean}, pos_rate > {self.min_pos_rate}")

        return "\n".join(lines)
