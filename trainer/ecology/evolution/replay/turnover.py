"""Turnover Calculator - 换手率计算。"""
import polars as pl
from typing import Dict


class TurnoverCalculator:
    """换手率计算器"""

    @classmethod
    def compute(cls, portfolio_history: pl.DataFrame) -> Dict:
        """计算换手率统计"""
        if portfolio_history.is_empty() or "turnover" not in portfolio_history.columns:
            return {"avg_turnover": 0.0, "max_turnover": 0.0, "total_turnover": 0.0}

        turnovers = portfolio_history["turnover"]
        return {
            "avg_turnover": float(turnovers.mean()),
            "max_turnover": float(turnovers.max()),
            "total_turnover": float(turnovers.sum()),
        }
