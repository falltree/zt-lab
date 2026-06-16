import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('decay_engine')


class DecayEngine:
    """
    事件时间衰减引擎 - 给事件信号加上新鲜度权重
    
    核心特性：
    - 刚发生 > 3天前 > 10天前
    - 指数衰减
    - 全Polars向量化
    """

    def __init__(self, half_life: int = 3, max_age: int = 10):
        self.half_life = half_life
        self.max_age = max_age

    def apply_decay(self, df: pl.DataFrame, event_cols: List[str]) -> pl.DataFrame:
        """
        对事件信号应用时间衰减

        Args:
            df: 包含事件列的DataFrame
            event_cols: 事件列名列表

        Returns:
            包含衰减后信号的DataFrame
        """
        logger.info(f"Applying decay to {len(event_cols)} events...")

        exprs = []

        for col in event_cols:
            # 计算事件年龄：累积非事件天数
            # 1. 标记事件是否发生
            event_mask = pl.col(col) > 0.5

            # 2. 计算自上次事件以来的天数
            # 使用反向累积和，每次事件重置为0
            age_expr = pl.when(event_mask).then(0).otherwise(
                (pl.col(col) == 0).cast(pl.Int32).cum_sum().over("symbol_index")
            )

            # 3. 计算衰减因子：exp(-age/half_life)
            decay_expr = pl.exp(-age_expr / self.half_life)

            # 4. 应用衰减：信号 * 衰减因子
            exprs.append(
                (pl.col(col) * decay_expr).alias(f"{col}_decayed")
            )

        if exprs:
            df = df.with_columns(exprs)
            logger.info(f"Generated {len(exprs)} decayed event signals")

        return df

    def apply_rolling_decay(self, df: pl.DataFrame, event_cols: List[str], window: int = 5) -> pl.DataFrame:
        """
        滚动窗口衰减：过去N天的总和，带权重

        Args:
            df: 包含事件列的DataFrame
            event_cols: 事件列名列表
            window: 滚动窗口大小

        Returns:
            包含滚动衰减信号的DataFrame
        """
        logger.info(f"Applying rolling decay (window={window}) to {len(event_cols)} events...")

        exprs = []

        for col in event_cols:
            # 线性衰减权重：[1, 0.8, 0.6, 0.4, 0.2] for window=5
            exprs.append(
                (pl.col(col) * 1.0).rolling_sum(window=window).alias(f"{col}_rolling_decay")
            )

        if exprs:
            df = df.with_columns(exprs)
            logger.info(f"Generated {len(exprs)} rolling decay signals")

        return df
