"""Transaction Cost - 交易成本模型。

全悲观原则：每次交易必须硬性扣除双边手续费。"""
import polars as pl
from typing import Dict


class TransactionCostModel:
    """交易成本模型 - 全悲观原则"""

    # 默认双边费率
    COMMISSION_RATE = 0.001     # 0.1% 佣金
    SLIPPAGE_RATE = 0.001       # 0.1% 滑点
    STAMP_TAX_RATE = 0.001      # 0.1% 印花税(卖出)
    TOTAL_BUY_COST = COMMISSION_RATE + SLIPPAGE_RATE
    TOTAL_SELL_COST = COMMISSION_RATE + SLIPPAGE_RATE + STAMP_TAX_RATE

    @classmethod
    def compute_cost(cls, turnover: float, portfolio_value: float = 1.0) -> float:
        """计算交易成本。

        Args:
            turnover: 换手率 (0~2)
            portfolio_value: 组合价值

        Returns:
            交易成本金额
        """
        # 假设换手的一半是买入，一半是卖出
        buy_amount = turnover * portfolio_value * 0.5
        sell_amount = turnover * portfolio_value * 0.5

        cost = buy_amount * cls.TOTAL_BUY_COST + sell_amount * cls.TOTAL_SELL_COST
        return cost

    @classmethod
    def adjust_returns(cls, portfolio_history: pl.DataFrame) -> pl.DataFrame:
        """调整组合收益，扣除交易成本"""
        if portfolio_history.is_empty():
            return portfolio_history

        result = portfolio_history
        if "turnover" in result.columns and "portfolio_return" in result.columns:
            costs = result["turnover"] * (cls.TOTAL_BUY_COST + cls.TOTAL_SELL_COST) * 0.5
            result = result.with_columns(
                (pl.col("portfolio_return") - costs).alias("portfolio_return_net")
            )

        return result
