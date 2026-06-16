import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('event_engine_v2')


class EventEngineV2:
    """
    高性能事件引擎 - 全Polars向量化实现

    核心特性：
    - 一次性列式计算所有事件
    - 无Python循环
    - 支持多种事件类型：上穿/下穿、突破、分位事件、连续状态

    Level 2: Event Factor（从Raw Factor生成）
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}

    def generate(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        一次性生成所有事件因子（无循环）

        Args:
            df: 包含原始因子的DataFrame

        Returns:
            pl.DataFrame: 添加了事件因子列的DataFrame
        """
        logger.info(f"Generating events for {len(df):,} records...")

        # 生成事件表达式（只使用存在的列）
        exprs = []
        available_cols = set(df.columns)

        # === MA 上穿 ===
        if "ma5" in available_cols and "ma20" in available_cols:
            exprs.append(
                (
                    (pl.col("ma5") > pl.col("ma20")) &
                    (pl.col("ma5").shift(1) <= pl.col("ma20").shift(1))
                ).cast(pl.Int8).alias("ev_ma_up")
            )

        # === MA 下穿 ===
        if "ma5" in available_cols and "ma20" in available_cols:
            exprs.append(
                (
                    (pl.col("ma5") < pl.col("ma20")) &
                    (pl.col("ma5").shift(1) >= pl.col("ma20").shift(1))
                ).cast(pl.Int8).alias("ev_ma_down")
            )

        # === 价格突破（上）===
        if "close" in available_cols:
            exprs.append(
                (
                    pl.col("close") > pl.col("close").rolling_max(20)
                ).cast(pl.Int8).alias("ev_break_up")
            )

        # === 价格突破（下）===
        if "close" in available_cols:
            exprs.append(
                (
                    pl.col("close") < pl.col("close").rolling_min(20)
                ).cast(pl.Int8).alias("ev_break_down")
            )

        # === 成交量爆发 ===
        if "vol" in available_cols:
            exprs.append(
                (
                    pl.col("vol") > pl.col("vol").rolling_mean(20) * 1.5
                ).cast(pl.Int8).alias("ev_vol_surge")
            )

        # === RSI上穿50 ===
        if "rsi2" in available_cols:
            exprs.append(
                (
                    (pl.col("rsi2") > 50) &
                    (pl.col("rsi2").shift(1) <= 50)
                ).cast(pl.Int8).alias("ev_rsi_up")
            )

        # === RSI下穿50 ===
        if "rsi2" in available_cols:
            exprs.append(
                (
                    (pl.col("rsi2") < 50) &
                    (pl.col("rsi2").shift(1) >= 50)
                ).cast(pl.Int8).alias("ev_rsi_down")
            )

        # === RSI超买 ===
        if "rsi2" in available_cols:
            exprs.append(
                (pl.col("rsi2") > 70).cast(pl.Int8).alias("ev_rsi_overbought")
            )

        # === RSI超卖 ===
        if "rsi2" in available_cols:
            exprs.append(
                (pl.col("rsi2") < 30).cast(pl.Int8).alias("ev_rsi_oversold")
            )

        # === CCI上穿0 ===
        if "cci" in available_cols:
            exprs.append(
                (
                    (pl.col("cci") > 0) &
                    (pl.col("cci").shift(1) <= 0)
                ).cast(pl.Int8).alias("ev_cci_up")
            )

        # === CCI下穿0 ===
        if "cci" in available_cols:
            exprs.append(
                (
                    (pl.col("cci") < 0) &
                    (pl.col("cci").shift(1) >= 0)
                ).cast(pl.Int8).alias("ev_cci_down")
            )

        # === CCI超买 ===
        if "cci" in available_cols:
            exprs.append(
                (pl.col("cci") > 100).cast(pl.Int8).alias("ev_cci_overbought")
            )

        # === CCI超卖 ===
        if "cci" in available_cols:
            exprs.append(
                (pl.col("cci") < -100).cast(pl.Int8).alias("ev_cci_oversold")
            )

        # === MACD金叉 ===
        if "dif" in available_cols and "dea" in available_cols:
            exprs.append(
                (
                    (pl.col("dif") > pl.col("dea")) &
                    (pl.col("dif").shift(1) <= pl.col("dea").shift(1))
                ).cast(pl.Int8).alias("ev_macd_up")
            )

        # === MACD死叉 ===
        if "dif" in available_cols and "dea" in available_cols:
            exprs.append(
                (
                    (pl.col("dif") < pl.col("dea")) &
                    (pl.col("dif").shift(1) >= pl.col("dea").shift(1))
                ).cast(pl.Int8).alias("ev_macd_down")
            )

        # === 布林带上轨突破 ===
        if "close" in available_cols:
            exprs.append(
                (
                    pl.col("close") > (pl.col("close").rolling_mean(20) + 2 * pl.col("close").rolling_std(20))
                ).cast(pl.Int8).alias("ev_bb_up")
            )

        # === 布林带下轨突破 ===
        if "close" in available_cols:
            exprs.append(
                (
                    pl.col("close") < (pl.col("close").rolling_mean(20) - 2 * pl.col("close").rolling_std(20))
                ).cast(pl.Int8).alias("ev_bb_down")
            )

        # === 价格在MA60上方 ===
        if "close" in available_cols and "ma60" in available_cols:
            exprs.append(
                (pl.col("close") > pl.col("ma60")).cast(pl.Int8).alias("ev_close_above_ma60")
            )

        # === 价格在MA60下方 ===
        if "close" in available_cols and "ma60" in available_cols:
            exprs.append(
                (pl.col("close") < pl.col("ma60")).cast(pl.Int8).alias("ev_close_below_ma60")
            )

        # === 横截面分位数排名 ===
        if "close" in available_cols:
            exprs.append(
                (
                    pl.col("close")
                    .rank("dense")
                    .over("date") / pl.count().over("date")
                ).alias("ev_pct_rank")
            )

        # === 连续上涨天数 ===
        if "close" in available_cols and "symbol_index" in available_cols:
            exprs.append(
                (
                    (pl.col("close") > pl.col("close").shift(1))
                    .over("symbol_index")
                    .rolling_sum(5)
                ).alias("ev_up_days_5")
            )

        # === 连续下跌天数 ===
        if "close" in available_cols and "symbol_index" in available_cols:
            exprs.append(
                (
                    (pl.col("close") < pl.col("close").shift(1))
                    .over("symbol_index")
                    .rolling_sum(5)
                ).alias("ev_down_days_5")
            )

        # === A股特化事件 - 资金行为 ===
        if "volume" in available_cols and "close" in available_cols:
            # 资金启动（放量上涨）
            exprs.append(
                (
                    (pl.col("volume") > pl.col("volume").rolling_mean(20).over("symbol_index") * 1.8) &
                    (pl.col("close") > pl.col("close").shift(1).over("symbol_index"))
                ).cast(pl.Int8).alias("ev_money_inflow")
            )
            # 洗盘（缩量回调）
            exprs.append(
                (
                    (pl.col("close") < pl.col("close").shift(1).over("symbol_index")) &
                    (pl.col("volume") < pl.col("volume").rolling_mean(10).over("symbol_index"))
                ).cast(pl.Int8).alias("ev_wash")
            )

        # === A股特化事件 - 情绪反转 ===
        if "close" in available_cols and "symbol_index" in available_cols:
            # 超跌反弹（5日跌12%以上）
            exprs.append(
                (
                    ((pl.col("close") / pl.col("close").shift(5).over("symbol_index")) - 1) < -0.12
                ).cast(pl.Int8).alias("ev_oversold")
            )
            # 连续上涨后转弱
            exprs.append(
                (
                    (((pl.col("close") / pl.col("close").shift(5).over("symbol_index")) - 1) > 0.15) &
                    (pl.col("close") < pl.col("close").shift(1).over("symbol_index"))
                ).cast(pl.Int8).alias("ev_exhaust")
            )

        # === A股特化事件 - 结构突破 ===
        if "close" in available_cols:
            # 突破60日新高
            exprs.append(
                (pl.col("close") > pl.col("close").rolling_max(60).over("symbol_index"))
                .cast(pl.Int8).alias("ev_break_60d")
            )
            # 假突破
            exprs.append(
                (
                    (pl.col("close") > pl.col("close").rolling_max(20).over("symbol_index")) &
                    (pl.col("close") < pl.col("close").shift(1).over("symbol_index"))
                ).cast(pl.Int8).alias("ev_fake_break")
            )
            # 缩量突破
            if "volume" in available_cols:
                exprs.append(
                    (
                        (pl.col("close") > pl.col("close").rolling_max(20).over("symbol_index")) &
                        (pl.col("volume") < pl.col("volume").rolling_mean(10).over("symbol_index"))
                    ).cast(pl.Int8).alias("ev_break_low_vol")
                )

        logger.info(f"Generated {len(exprs)} event expressions")

        return df.with_columns(exprs)

    def get_event_list(self) -> List[str]:
        """获取所有事件因子名称"""
        return [
            "ev_ma_up", "ev_ma_down",
            "ev_break_up", "ev_break_down",
            "ev_vol_surge",
            "ev_rsi_up", "ev_rsi_down",
            "ev_rsi_overbought", "ev_rsi_oversold",
            "ev_cci_up", "ev_cci_down",
            "ev_cci_overbought", "ev_cci_oversold",
            "ev_macd_up", "ev_macd_down",
            "ev_bb_up", "ev_bb_down",
            "ev_close_above_ma60", "ev_close_below_ma60",
            "ev_pct_rank",
            "ev_up_days_5", "ev_down_days_5",
        ]

    def get_event_summary(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        获取事件统计摘要（全向量化计算）

        Returns:
            DataFrame: 每个事件的统计信息
        """
        event_cols = [c for c in df.columns if c.startswith("ev_")]

        if not event_cols:
            return pl.DataFrame()

        summary_data = []
        for col in event_cols:
            daily_counts = (
                df.group_by("date")
                .agg(pl.col(col).sum().alias("count"))
            )
            avg_per_day = daily_counts.select(pl.col("count").mean()).item()

            summary_data.append({
                'event': col,
                'total_count': df[col].sum(),
                'avg_per_day': avg_per_day,
                'coverage_rate': df[col].mean()
            })

        return pl.DataFrame(summary_data).sort('total_count', descending=True)