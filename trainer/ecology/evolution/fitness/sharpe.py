"""Sharpe Fitness - 基于夏普比率的适应度评估。"""
from trainer.ecology.evolution.replay.pnl import PnLCalculator


class SharpeFitness:
    @classmethod
    def compute(cls, portfolio_history) -> float:
        metrics = PnLCalculator.compute_metrics(portfolio_history)
        return metrics.get("sharpe", 0.0)
