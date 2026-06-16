import polars as pl
from typing import List, Callable
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_templates')


class AlphaTemplates:
    """
    Alpha语义模板系统 - 定义有交易逻辑的Alpha结构

    三大类模板：
    1. Trend Continuation（趋势延续）
    2. Mean Reversion（反转）
    3. Breakout（突破）
    """

    @staticmethod
    def trend_continuation() -> Callable[[pl.DataFrame], List[pl.Expr]]:
        """
        趋势延续类Alpha模板

        核心逻辑：
        - 趋势信号 + 强度/动量因子
        """
        def generate(df: pl.DataFrame) -> List[pl.Expr]:
            exprs = []
            available_cols = set(df.columns)

            # 趋势 + ADX强度
            if "ev_ma_up" in available_cols and "adx" in available_cols:
                exprs.append(
                    (pl.col("ev_ma_up") * pl.col("adx")).alias("a_trend_adx")
                )

            # 趋势 + 动量
            if "ev_ma_up" in available_cols and "zl3" in available_cols:
                exprs.append(
                    (pl.col("ev_ma_up") * pl.col("zl3")).alias("a_trend_mom")
                )

            # 趋势 + 波动率
            if "ev_ma_up" in available_cols and "std" in available_cols:
                exprs.append(
                    (pl.col("ev_ma_up") * pl.col("std")).alias("a_trend_vol")
                )

            # 趋势 + 成交量
            if "ev_ma_up" in available_cols and "volume" in available_cols:
                exprs.append(
                    (pl.col("ev_ma_up") * pl.col("volume")).alias("a_trend_vol")
                )

            # 短期趋势确认
            if "ev_ma_up" in available_cols and "return_1d" in available_cols:
                exprs.append(
                    (pl.col("ev_ma_up") * pl.col("return_1d")).alias("a_trend_conf")
                )

            logger.info(f"Generated {len(exprs)} trend continuation alphas")
            return exprs

        return generate

    @staticmethod
    def mean_reversion() -> Callable[[pl.DataFrame], List[pl.Expr]]:
        """
        反转类Alpha模板

        核心逻辑：
        - 超卖/超买信号 + 反向动量
        """
        def generate(df: pl.DataFrame) -> List[pl.Expr]:
            exprs = []
            available_cols = set(df.columns)

            # RSI超卖反弹
            if "ev_rsi_oversold" in available_cols and "zl3" in available_cols:
                exprs.append(
                    (pl.col("ev_rsi_oversold") * -pl.col("zl3")).alias("a_revert_rsi")
                )

            # CCI反转
            if "ev_cci_low" in available_cols and "zl3" in available_cols:
                exprs.append(
                    (pl.col("ev_cci_low") * -pl.col("zl3")).alias("a_revert_cci")
                )

            # 布林带下轨回归
            if "ev_band_low" in available_cols and "zl3" in available_cols:
                exprs.append(
                    (pl.col("ev_band_low") * -pl.col("zl3")).alias("a_band_revert")
                )

            # 极端情绪反转
            if "ev_rsi_oversold" in available_cols and "adx" in available_cols:
                exprs.append(
                    (pl.col("ev_rsi_oversold") * pl.col("adx")).alias("a_revert_adx")
                )

            # 成交量反转
            if "ev_rsi_oversold" in available_cols and "volume" in available_cols:
                exprs.append(
                    (pl.col("ev_rsi_oversold") * pl.col("volume")).alias("a_revert_vol")
                )

            # CCI + ADX反转
            if "ev_cci_low" in available_cols and "adx" in available_cols:
                exprs.append(
                    (pl.col("ev_cci_low") * pl.col("adx")).alias("a_revert_cci_adx")
                )

            logger.info(f"Generated {len(exprs)} mean reversion alphas")
            return exprs

        return generate

    @staticmethod
    def breakout() -> Callable[[pl.DataFrame], List[pl.Expr]]:
        """
        突破类Alpha模板

        核心逻辑：
        - 突破信号 + 确认因子
        """
        def generate(df: pl.DataFrame) -> List[pl.Expr]:
            exprs = []
            available_cols = set(df.columns)

            # 突破 + 波动确认
            if "ev_break" in available_cols and "std" in available_cols:
                exprs.append(
                    (pl.col("ev_break") * pl.col("std")).alias("a_break_vol")
                )

            # 突破 + 动量
            if "ev_break" in available_cols and "zl3" in available_cols:
                exprs.append(
                    (pl.col("ev_break") * pl.col("zl3")).alias("a_break_mom")
                )

            # 突破 + ADX
            if "ev_break" in available_cols and "adx" in available_cols:
                exprs.append(
                    (pl.col("ev_break") * pl.col("adx")).alias("a_break_adx")
                )

            # 突破 + 成交量
            if "ev_break" in available_cols and "volume" in available_cols:
                exprs.append(
                    (pl.col("ev_break") * pl.col("volume")).alias("a_break_volume")
                )

            logger.info(f"Generated {len(exprs)} breakout alphas")
            return exprs

        return generate

    @staticmethod
    def momentum() -> Callable[[pl.DataFrame], List[pl.Expr]]:
        """
        动量类Alpha模板

        核心逻辑：
        - 动量信号 + 加速因子
        """
        def generate(df: pl.DataFrame) -> List[pl.Expr]:
            exprs = []
            available_cols = set(df.columns)

            # 动量延续
            if "ev_ma_up" in available_cols and "zl3" in available_cols:
                exprs.append(
                    (pl.col("ev_ma_up") * pl.col("zl3")).alias("a_mom_cont")
                )

            # 相对强弱
            if "ev_rsi_up" in available_cols and "zl3" in available_cols:
                exprs.append(
                    (pl.col("ev_rsi_up") * pl.col("zl3")).alias("a_mom_rsi")
                )

            logger.info(f"Generated {len(exprs)} momentum alphas")
            return exprs

        return generate

    @staticmethod
    def get_all_templates() -> List[Callable[[pl.DataFrame], List[pl.Expr]]]:
        """获取所有模板"""
        return [
            AlphaTemplates.trend_continuation(),
            AlphaTemplates.mean_reversion(),
            AlphaTemplates.breakout(),
            AlphaTemplates.momentum()
        ]