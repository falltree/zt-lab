"""Cross-era Validation - 跨时代验证。

Era Rotation方式验证Alpha的市场迁移能力。
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
from core.logger import Logger

logger = Logger.get_logger("cross_era", "trainhub")


class CrossEraValidator:
    """跨时代验证器"""

    @classmethod
    def validate(cls, genome: Genome, cs_df: pl.DataFrame = None,
                 label_df: pl.DataFrame = None,
                 n_folds: int = 4) -> Dict:
        """Era Rotation验证。

        将数据按时间分为n_folds段，每次用前N-1段训练(评估)，最后1段测试。
        返回: {
            "folds": [{train_start, train_end, test_start, test_end, sharpe, ic, ann_ret, mdd}],
            "mean_test_sharpe": float,
            "min_test_sharpe": float,
            "cross_era_survival": float,
        }
        """
        if cs_df is None:
            cs_df = EvaluationPipeline._load_cs_data()
        if label_df is None:
            label_df = EvaluationPipeline._load_label_data()

        dates = sorted(cs_df["date"].unique().to_list())
        if len(dates) < 60:
            logger.warning("Not enough dates for cross-era validation")
            return cls._empty_result()

        fold_size = len(dates) // n_folds
        folds = []

        for i in range(n_folds):
            test_start_idx = i * fold_size
            test_end_idx = min((i + 1) * fold_size, len(dates))
            train_start_idx = 0
            train_end_idx = test_start_idx

            if train_end_idx - train_start_idx < 20 or test_end_idx - test_start_idx < 20:
                continue

            test_dates = dates[test_start_idx:test_end_idx]
            test_cs = cs_df.filter(pl.col("date").is_in(test_dates))

            if test_cs.is_empty():
                continue

            replay_result = PortfolioReplay.replay(test_cs, genome, label_df)
            stats = cls._extract_stats(replay_result)

            fold_info = {
                "fold": i,
                "test_start": str(test_dates[0]),
                "test_end": str(test_dates[-1]),
                "n_test_days": len(test_dates),
                **stats,
            }
            folds.append(fold_info)
            logger.info(
                f"  Fold {i}: {test_dates[0]}~{test_dates[-1]} "
                f"sharpe={stats['sharpe']:.2f} ic={stats['ic']:.4f} "
                f"ann_ret={stats['ann_ret']:.4f} mdd={stats['mdd']:.4f}"
            )

        test_sharpes = [f["sharpe"] for f in folds]
        mean_sharpe = float(np.mean(test_sharpes)) if test_sharpes else 0.0
        min_sharpe = float(np.min(test_sharpes)) if test_sharpes else 0.0

        survival_count = sum(1 for s in test_sharpes if s > 0)
        cross_era_survival = survival_count / len(test_sharpes) if test_sharpes else 0.0

        result = {
            "folds": folds,
            "mean_test_sharpe": round(mean_sharpe, 2),
            "min_test_sharpe": round(min_sharpe, 2),
            "cross_era_survival": round(cross_era_survival, 4),
            "sharpe_std": round(float(np.std(test_sharpes)), 2) if test_sharpes else 0.0,
        }

        logger.info(f"=== Cross-era Summary ===")
        logger.info(f"  Mean Sharpe: {mean_sharpe:.2f}")
        logger.info(f"  Min Sharpe: {min_sharpe:.2f}")
        logger.info(f"  Sharpe Std: {result['sharpe_std']:.2f}")
        logger.info(f"  Survival: {cross_era_survival:.2%}")

        return result

    @classmethod
    def _extract_stats(cls, replay_result: Dict) -> Dict:
        if not replay_result or "portfolio_history" not in replay_result:
            return {"sharpe": 0.0, "ic": 0.0, "ann_ret": 0.0, "mdd": 0.0}

        history = replay_result["portfolio_history"]
        if isinstance(history, pl.DataFrame):
            if history.is_empty():
                return {"sharpe": 0.0, "ic": 0.0, "ann_ret": 0.0, "mdd": 0.0}
            returns = history["portfolio_return_net"].to_numpy()
            ic_col = "ic" if "ic" in history.columns else None
            ics = history[ic_col].to_numpy() if ic_col else np.array([])
        elif isinstance(history, list):
            if not history:
                return {"sharpe": 0.0, "ic": 0.0, "ann_ret": 0.0, "mdd": 0.0}
            returns = np.array([h["portfolio_return_net"] for h in history])
            ics = np.array([h["ic"] for h in history if h["ic"] != 0.0])
        else:
            return {"sharpe": 0.0, "ic": 0.0, "ann_ret": 0.0, "mdd": 0.0}

        arr = np.array(returns, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return {"sharpe": 0.0, "ic": 0.0, "ann_ret": 0.0, "mdd": 0.0}

        mean_ret = float(np.mean(arr))
        std_ret = float(np.std(arr))
        sharpe = mean_ret / (std_ret + 1e-8) * np.sqrt(252) if std_ret > 0 else 0.0
        ann_ret = mean_ret * 252
        cum_ret = np.cumsum(arr)
        mdd = float(np.max(np.maximum.accumulate(cum_ret) - cum_ret)) if len(cum_ret) > 0 else 0.0

        if isinstance(ics, np.ndarray) and len(ics) > 0:
            ics = ics[~np.isnan(ics)]
            ics = ics[ics != 0.0]
        mean_ic = float(np.mean(ics)) if len(ics) > 0 else 0.0

        return {
            "sharpe": round(sharpe, 2),
            "ic": round(mean_ic, 4),
            "ann_ret": round(ann_ret, 4),
            "mdd": round(mdd, 4),
        }

    @classmethod
    def _empty_result(cls) -> Dict:
        return {
            "folds": [],
            "mean_test_sharpe": 0.0,
            "min_test_sharpe": 0.0,
            "cross_era_survival": 0.0,
            "sharpe_std": 0.0,
        }
