import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('event_engine_v3')


class EventEngineV3:
    """
    高性能连续信号事件引擎 - 把0/1事件升级为连续信号
    
    核心特性：
    - 事件 → 连续强度（strength）
    - 0/1 → [-1, 1] 或 [0, 1]
    - 全Polars向量化
    - 支持时间衰减（decay）
    
    Level 2: Event Factor（从Raw Factor生成连续信号）
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}

    def generate(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        生成连续信号事件（非0/1）

        Args:
            df: 包含原始因子的DataFrame

        Returns:
            pl.DataFrame: 添加了事件强度列的DataFrame
        """
        logger.info(f"Generating continuous events for {len(df):,} records...")

        exprs = []
        available_cols = set(df.columns)

        # === MA趋势强度 ===
        if "ma5" in available_cols and "ma20" in available_cols:
            # 连续MA强度 -5 → +5
            exprs.append(
                ((pl.col("ma5") / pl.col("ma20")) - 1).clip(-0.05, 0.05).alias("ev_ma_strength")
            )

        # === 价格突破强度 ===
        if "close" in available_cols:
            # 突破强度：当前价格/滚动窗口最高
            exprs.append(
                (pl.col("close") / pl.col("close").rolling_max(20) - 1).clip(-0.1, 0.1).alias("ev_break_strength")
            )
            # 60日新高强度
            exprs.append(
                (pl.col("close") / pl.col("close").rolling_max(60) - 1).clip(-0.1, 0.2).alias("ev_break_60d_strength")
            )

        # === 成交量强度 ===
        if "volume" in available_cols:
            # 成交量强度：当前/平均
            exprs.append(
                (pl.col("volume") / pl.col("volume").rolling_mean(20).over("symbol_index") - 1).clip(-0.5, 2.0).alias("ev_vol_strength")
            )

        # === RSI强度 ===
        if "rsi2" in available_cols:
            # RSI强度：归一化到[-1, 1]
            exprs.append(((pl.col("rsi2") / 50) - 1).clip(-1, 1).alias("ev_rsi_strength"))
            # RSI超卖强度（0-1）
            exprs.append(((-pl.col("rsi2") + 30) / 30).clip(0, 1).alias("ev_rsi_oversold_strength"))
            # RSI超买强度（0-1）
            exprs.append(((pl.col("rsi2") - 70) / 30).clip(0, 1).alias("ev_rsi_overbought_strength"))

        # === CCI强度 ===
        if "cci" in available_cols:
            # CCI强度：归一化到[-1, 1]
            exprs.append((pl.col("cci") / 100).clip(-1, 1).alias("ev_cci_strength"))
            # CCI超卖强度
            exprs.append(((-pl.col("cci") - 100) / 100).clip(0, 1).alias("ev_cci_oversold_strength"))
            # CCI超买强度
            exprs.append(((pl.col("cci") - 100) / 100).clip(0, 1).alias("ev_cci_overbought_strength"))

        # === A股特化：资金强度 ===
        if "volume" in available_cols and "close" in available_cols:
            # 资金流入强度：放量上涨
            exprs.append(
                (
                    (pl.col("volume") > pl.col("volume").rolling_mean(20).over("symbol_index") * 1.5).cast(pl.Float32) *
                    ((pl.col("close") / pl.col("close").shift(1).over("symbol_index")) - 1).clip(-0.05, 0.1)
                ).alias("ev_money_inflow_strength")
            )
            # 洗盘强度：缩量回调
            exprs.append(
                (
                    (pl.col("volume") < pl.col("volume").rolling_mean(10).over("symbol_index")).cast(pl.Float32) *
                    -((pl.col("close") / pl.col("close").shift(1).over("symbol_index")) - 1).clip(-0.1, 0.05)
                ).alias("ev_wash_strength")
            )

        # === A股特化：情绪反转强度 ===
        if "close" in available_cols:
            # 超跌强度：5日跌幅
            ret5 = (pl.col("close") / pl.col("close").shift(5).over("symbol_index")) - 1
            exprs.append((-ret5).clip(0, 0.3).alias("ev_oversold_strength"))
            # 衰竭强度：连续上涨后转弱
            exprs.append(
                (
                    (ret5 > 0.15).cast(pl.Float32) *
                    (-(pl.col("close") / pl.col("close").shift(1).over("symbol_index")) + 1).clip(0, 0.1)
                ).alias("ev_exhaust_strength")
            )

        # === MACD强度 ===
        if "dif" in available_cols and "dea" in available_cols:
            # MACD强度
            exprs.append(((pl.col("dif") - pl.col("dea")) * 10).clip(-1, 1).alias("ev_macd_strength"))

        # === 布林带强度 ===
        if "close" in available_cols:
            bb_mid = pl.col("close").rolling_mean(20)
            bb_std = pl.col("close").rolling_std(20)
            exprs.append(
                ((pl.col("close") - bb_mid) / (bb_std + 1e-8)).clip(-3, 3).alias("ev_bb_strength")
            )

        # === 价格位置强度 ===
        if "close" in available_cols and "ma60" in available_cols:
            exprs.append(
                ((pl.col("close") / pl.col("ma60")) - 1).clip(-0.2, 0.2).alias("ev_close_ma60_strength")
            )

        logger.info(f"Generated {len(exprs)} continuous event expressions")
        return df.with_columns(exprs)

    def get_event_list(self) -> List[str]:
        """获取所有连续事件因子名称"""
        return [
            "ev_ma_strength",
            "ev_break_strength",
            "ev_break_60d_strength",
            "ev_vol_strength",
            "ev_rsi_strength",
            "ev_rsi_oversold_strength",
            "ev_rsi_overbought_strength",
            "ev_cci_strength",
            "ev_cci_oversold_strength",
            "ev_cci_overbought_strength",
            "ev_money_inflow_strength",
            "ev_wash_strength",
            "ev_oversold_strength",
            "ev_exhaust_strength",
            "ev_macd_strength",
            "ev_bb_strength",
            "ev_close_ma60_strength"
        ]
