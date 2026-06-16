"""PnL Calculator - 盈亏计算。"""
import numpy as np
import polars as pl
from typing import Dict


class PnLCalculator:
    """盈亏计算器"""

    @classmethod
    def compute_metrics(cls, portfolio_history: pl.DataFrame) -> Dict:
        """计算PnL相关指标"""
        if portfolio_history.is_empty():
            return {"total_return": 0.0, "annual_return": 0.0, "max_drawdown": 0.0, "sharpe": 0.0}

        col = "portfolio_return_net" if "portfolio_return_net" in portfolio_history.columns else "portfolio_return"
        if col not in portfolio_history.columns:
            return {"total_return": 0.0, "annual_return": 0.0, "max_drawdown": 0.0, "sharpe": 0.0}

        returns = portfolio_history[col].to_numpy()
        returns = returns[~np.isnan(returns)]

        if len(returns) == 0:
            return {"total_return": 0.0, "annual_return": 0.0, "max_drawdown": 0.0, "sharpe": 0.0}

        # Total return
        total_return = float(np.sum(returns))

        # Annualized return (252 trading days)
        n_days = len(returns)
        annual_return = total_return * (252 / n_days) if n_days > 0 else 0.0

        # Max drawdown
        cum_pnl = np.cumsum(returns)
        running_max = np.maximum.accumulate(cum_pnl)
        drawdowns = cum_pnl - running_max
        max_drawdown = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

        # Sharpe ratio (annualized)
        if np.std(returns) > 0:
            sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(252))
        else:
            sharpe = 0.0

        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "max_drawdown": max_drawdown,
            "sharpe": sharpe,
            "n_days": n_days,
        }
