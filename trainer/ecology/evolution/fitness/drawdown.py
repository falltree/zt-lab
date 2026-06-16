"""Drawdown Fitness - 基于最大回撤的惩罚。"""
from trainer.ecology.evolution.replay.pnl import PnLCalculator


class DrawdownFitness:
    @classmethod
    def compute(cls, portfolio_history) -> float:
        """返回回撤惩罚 (0=无回撤, 越大越差)"""
        metrics = PnLCalculator.compute_metrics(portfolio_history)
        mdd = abs(metrics.get("max_drawdown", 0.0))
        # 指数级惩罚
        return min(1.0, mdd * 5.0)  # 20%回撤=1.0惩罚
