"""Regime Walkforward - 市场状态感知的Walkforward验证。"""
import polars as pl
from typing import Dict, List, Tuple
from core.logger import Logger

logger = Logger.get_logger("regime_walkforward", "trainhub")


class RegimeWalkforward:
    """市场状态感知Walkforward"""

    @classmethod
    def walkforward(cls, cs_df: pl.DataFrame, genome,
                    n_folds: int = 5) -> List[Dict]:
        """执行regime-aware walkforward验证"""
        dates = sorted(cs_df["date"].unique().to_list())
        if len(dates) < n_folds * 20:
            logger.warning(f"Not enough data for {n_folds}-fold walkforward")
            return []

        fold_size = len(dates) // n_folds
        results = []

        for fold in range(n_folds):
            # Train: all data before fold
            train_end = fold * fold_size
            # Test: fold period
            test_start = train_end
            test_end = min(test_start + fold_size, len(dates))

            train_dates = dates[:train_end]
            test_dates = dates[test_start:test_end]

            results.append({
                "fold": fold,
                "train_dates": (str(train_dates[0]) if train_dates else "",
                               str(train_dates[-1]) if train_dates else ""),
                "test_dates": (str(test_dates[0]) if test_dates else "",
                              str(test_dates[-1]) if test_dates else ""),
                "train_size": len(train_dates),
                "test_size": len(test_dates),
            })

        return results
