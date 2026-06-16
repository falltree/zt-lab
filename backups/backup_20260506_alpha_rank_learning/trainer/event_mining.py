import polars as pl
from typing import List, Dict
from utils.logger import AlphaLogger

logger = AlphaLogger('event_mining')


class EventMining:
    """
    事件挖掘器 - 自动生成候选事件

    核心规则（可控规模）：
    1. 阈值事件（threshold）- 因子处于极端分位
    2. 变化事件（delta）- 因子方向发生变化
    3. z-score事件 - 因子偏离均值

    控制参数：
    - MAX_EVENTS = 200（防止爆炸）
    """

    MAX_EVENTS = 200

    def __init__(self):
        pass

    def generate(self, df: pl.DataFrame, factors: List[str]) -> pl.DataFrame:
        """
        生成候选事件（含A股特化事件）

        Args:
            df: 包含状态编码的数据
            factors: 原始因子列名列表

        Returns:
            添加了事件列的DataFrame
        """
        logger.info(f"Generating events from {len(factors)} factors...")

        exprs = []

        for col in factors:
            if f"{col}_pct" not in df.columns:
                continue

            # === 1️⃣ 极端值（分位数）===
            # 高极端
            exprs.append(
                (pl.col(f"{col}_pct") > 0.9)
                .cast(pl.Int8)
                .alias(f"ev_{col}_high")
            )

            # 低极端
            exprs.append(
                (pl.col(f"{col}_pct") < 0.1)
                .cast(pl.Int8)
                .alias(f"ev_{col}_low")
            )

            # === 2️⃣ 状态变化（拐点）===
            # 向上拐
            exprs.append(
                (
                    (pl.col(f"{col}_dir") == 1) &
                    (pl.col(f"{col}_dir").shift(1).over("symbol_index") <= 0)
                ).cast(pl.Int8)
                .alias(f"ev_{col}_upturn")
            )

            # 向下拐
            exprs.append(
                (
                    (pl.col(f"{col}_dir") == -1) &
                    (pl.col(f"{col}_dir").shift(1).over("symbol_index") >= 0)
                ).cast(pl.Int8)
                .alias(f"ev_{col}_downturn")
            )

            # === 3️⃣ z-score 极端 ===
            if f"{col}_z" in df.columns:
                exprs.append(
                    (pl.col(f"{col}_z") > 2)
                    .cast(pl.Int8)
                    .alias(f"ev_{col}_z_high")
                )

                exprs.append(
                    (pl.col(f"{col}_z") < -2)
                    .cast(pl.Int8)
                    .alias(f"ev_{col}_z_low")
                )

        # === 4️⃣ A股特化事件 ===
        logger.info("Adding A-share specific events...")

        if "volume" in df.columns and "return_1d" in df.columns:
            # 资金启动（放量上涨）
            exprs.append(
                (
                    (pl.col("volume") > pl.col("volume").rolling_mean(20).over("symbol_index") * 1.8) &
                    (pl.col("return_1d") > 0)
                ).cast(pl.Int8)
                .alias("ev_money_inflow")
            )

            # 洗盘（缩量回调）
            exprs.append(
                (
                    (pl.col("return_1d") < 0) &
                    (pl.col("volume") < pl.col("volume").rolling_mean(10).over("symbol_index"))
                ).cast(pl.Int8)
                .alias("ev_wash")
            )

            # 计算5日收益
            if "return_1d" in df.columns:
                df = df.with_columns([
                    (pl.col("return_1d") + 1).cumprod().over("symbol_index").shift(5).alias("_cumprod_5d"),
                    (pl.col("return_1d") + 1).cumprod().over("symbol_index").alias("_cumprod")
                ])
                df = df.with_columns([
                    (pl.col("_cumprod") / pl.col("_cumprod_5d") - 1).alias("return_5d")
                ])

            # 超跌反弹
            exprs.append(
                (pl.col("return_5d") < -0.12)
                .cast(pl.Int8)
                .alias("ev_oversold")
            )

            # 连续上涨后转弱
            exprs.append(
                (
                    (pl.col("return_5d") > 0.15) &
                    (pl.col("return_1d") < 0)
                ).cast(pl.Int8)
                .alias("ev_exhaust")
            )

        if "close" in df.columns:
            # 突破60日新高
            exprs.append(
                (pl.col("close") > pl.col("close").rolling_max(60).over("symbol_index"))
                .cast(pl.Int8)
                .alias("ev_break_60d")
            )

            # 假突破
            exprs.append(
                (
                    (pl.col("close") > pl.col("close").rolling_max(20).over("symbol_index")) &
                    (pl.col("return_1d") < 0)
                ).cast(pl.Int8)
                .alias("ev_fake_break")
            )

            # 缩量突破
            exprs.append(
                (
                    (pl.col("close") > pl.col("close").rolling_max(20).over("symbol_index")) &
                    (pl.col("volume") < pl.col("volume").rolling_mean(10).over("symbol_index"))
                ).cast(pl.Int8)
                .alias("ev_break_low_vol")
            )

        # 限制事件数量
        if len(exprs) > self.MAX_EVENTS:
            logger.info(f"Limiting events from {len(exprs)} to {self.MAX_EVENTS}")
            exprs = exprs[:self.MAX_EVENTS]

        if exprs:
            df = df.with_columns(exprs)

        logger.info(f"Generated {len(exprs)} candidate events")
        return df

    def get_event_list(self, df: pl.DataFrame) -> List[str]:
        """获取生成的事件列表"""
        return [c for c in df.columns if c.startswith("ev_")]
