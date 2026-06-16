import polars as pl
from typing import Dict, List
from utils.logger import AlphaLogger

logger = AlphaLogger('continuous_alpha_generator')


class ContinuousAlphaGenerator:
    """
    连续信号Alpha生成器 - 基于连续事件强度而非0/1
    
    核心特性：
    - 连续事件 × 连续因子（非0/1）
    - 有语义的组合（不是随机）
    - 全Polars向量化
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.max_alphas = self.config.get("max_alphas", 100)

    def generate(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        生成连续信号Alpha组合

        Args:
            df: 包含事件和因子的DataFrame

        Returns:
            添加了Alpha列的DataFrame
        """
        logger.info("Generating continuous alphas...")

        exprs = []
        event_cols = [c for c in df.columns if "strength" in c]
        factor_cols = [c for c in df.columns if not c.startswith(("symbol_index", "date", "close", "open", "high", "low", "volume", "return", "label", "future", "ev_", "a_"))]

        logger.info(f"Found {len(event_cols)} continuous events")
        logger.info(f"Found {len(factor_cols)} continuous factors")

        # === 第一大类：事件强度 × 因子 ===
        # 有语义的组合：趋势事件 × 趋势因子
        if "ev_ma_strength" in event_cols and "adx" in factor_cols:
            exprs.append(
                (pl.col("ev_ma_strength") * pl.col("adx")).alias("a_ma_trend_adx")
            )

        if "ev_break_strength" in event_cols and "vol" in factor_cols:
            exprs.append(
                (pl.col("ev_break_strength") * (pl.col("vol"))).alias("a_break_vol")
            )

        # 情绪反转类：超卖 × 超卖因子
        if "ev_rsi_oversold_strength" in event_cols:
            for factor in factor_cols[:5]:
                exprs.append(
                    (pl.col("ev_rsi_oversold_strength") * (-pl.col(factor))).alias(f"a_rsi_oversold_{factor}")
                )

        if "ev_oversold_strength" in event_cols and "zl3" in factor_cols:
            exprs.append(
                (pl.col("ev_oversold_strength") * (-pl.col("zl3"))).alias("a_oversold_zl3")
            )

        # 资金类：资金流入 × 动量
        if "ev_money_inflow_strength" in event_cols and "zl3" in factor_cols:
            exprs.append(
                (pl.col("ev_money_inflow_strength") * pl.col("zl3")).alias("a_money_flow_zl3")
            )

        if "ev_wash_strength" in event_cols and "adx" in factor_cols:
            exprs.append(
                (pl.col("ev_wash_strength") * pl.col("adx")).alias("a_wash_adx")
            )

        # 突破类：突破强度 × 量比
        if "ev_break_60d_strength" in event_cols and "vol" in factor_cols:
            exprs.append(
                (pl.col("ev_break_60d_strength") * (pl.col("vol") / pl.col("vol").rolling_mean(20))).alias("a_break_60d_vol_ratio")
            )

        if "ev_exhaust_strength" in event_cols and "adx" in factor_cols:
            exprs.append(
                (pl.col("ev_exhaust_strength") * (-pl.col("adx"))).alias("a_exhaust_adx")
            )

        # === 第二大类：多事件组合 ===
        # 超卖 + 放量
        if "ev_rsi_oversold_strength" in event_cols and "ev_vol_strength" in event_cols:
            exprs.append(
                (pl.col("ev_rsi_oversold_strength") * pl.col("ev_vol_strength")).alias("a_oversold_vol")
            )

        # 突破 + MACD
        if "ev_break_strength" in event_cols and "ev_macd_strength" in event_cols:
            exprs.append(
                (pl.col("ev_break_strength") * pl.col("ev_macd_strength")).alias("a_break_macd")
            )

        # === 第三大类：单个事件强度本身 ===
        for col in event_cols[:10]:
            exprs.append(pl.col(col).alias(f"a_{col.replace('ev_', '')}"))

        # === 第四大类：事件 + 布林带位置 ===
        if "ev_bb_strength" in event_cols:
            exprs.append(pl.col("ev_bb_strength").alias("a_bb_reversion"))
            if "adx" in factor_cols:
                exprs.append(
                    (pl.col("ev_bb_strength") * (-pl.col("adx"))).alias("a_bb_adx_reversion")
                )

        # === 限制Alpha数量 ===
        if len(exprs) > self.max_alphas:
            logger.info(f"Limiting alphas from {len(exprs)} to {self.max_alphas}")
            exprs = exprs[:self.max_alphas]

        if exprs:
            df = df.with_columns(exprs)
            logger.info(f"Generated {len(exprs)} continuous alphas")

        return df

    def get_alpha_list(self, df: pl.DataFrame) -> List[str]:
        """获取Alpha列表"""
        return [c for c in df.columns if c.startswith("a_")]
