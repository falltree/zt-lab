import polars as pl
from typing import Dict, List
from utils.logger import AlphaLogger

logger = AlphaLogger('event_selector')


class EventSelector:
    """
    事件选择器 - 筛选高质量事件

    筛选标准：
    - IC均值 > 0.005
    - 正率 > 55%
    - 触发次数 > 1000
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_ic_mean = self.config.get('min_ic_mean', 0.005)
        self.min_pos_rate = self.config.get('min_pos_rate', 0.55)
        self.min_count = self.config.get('min_count', 1000)
        self.max_events = self.config.get('max_events', 50)

    def select(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        筛选高质量事件

        Args:
            df: 事件评估结果

        Returns:
            筛选后的事件
        """
        if df.is_empty():
            return df

        logger.info(f"Selecting events from {df.height} candidates...")

        filtered = df.filter(
            (pl.col("ic_mean") > self.min_ic_mean) &
            (pl.col("pos_rate") > self.min_pos_rate) &
            (pl.col("count") > self.min_count)
        ).sort("ic_mean", descending=True)

        # 限制最终事件数量
        if filtered.height > self.max_events:
            filtered = filtered.head(self.max_events)

        logger.info(f"Selected {filtered.height} high-quality events")

        return filtered

    def select_top_by_ic(self, df: pl.DataFrame, top_k: int = 10) -> pl.DataFrame:
        """按IC均值选Top K"""
        return df.sort("ic_mean", descending=True).head(top_k)

    def select_top_by_ir(self, df: pl.DataFrame, top_k: int = 10) -> pl.DataFrame:
        """按IC_IR选Top K"""
        return df.sort("ic_ir", descending=True).head(top_k)

    def get_selected_event_list(self, df: pl.DataFrame) -> List[str]:
        """获取选中的事件列表"""
        return df["event"].to_list() if not df.is_empty() else []

    def get_selection_summary(self, df: pl.DataFrame) -> str:
        """生成筛选摘要"""
        if df.is_empty():
            return "No events selected"

        lines = []
        lines.append("=" * 60)
        lines.append("Event Selection Summary")
        lines.append("=" * 60)

        lines.append(f"\n📊 筛选标准：")
        lines.append(f"  - IC均值 > {self.min_ic_mean}")
        lines.append(f"  - 正率 > {self.min_pos_rate}")
        lines.append(f"  - 触发次数 > {self.min_count}")

        lines.append(f"\n📈 筛选结果：")
        lines.append(f"  - 候选事件: {df.height}")
        lines.append(f"  - 最大保留: {self.max_events}")

        return "\n".join(lines)
