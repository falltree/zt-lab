"""Regime Tester - 市场状态压力测试。

对Champion分别在不同regime下回测，验证Alpha是否跨市场存活。
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
from trainer.ecology.stress.regime_map import RegimeMap
from trainer.ecology.evolution.orchestration.evaluation import EvaluationPipeline
from core.logger import Logger

logger = Logger.get_logger("regime_tester", "trainhub")


class RegimeTester:
    """市场状态压力测试器"""

    @classmethod
    def test(cls, genome: Genome, cs_df: pl.DataFrame = None,
             label_df: pl.DataFrame = None) -> Dict:
        """对Genome执行Regime Stress Test。

        返回: {
            "overall": {sharpe, ic, ann_ret, mdd},
            "bull": {sharpe, ic, ann_ret, mdd, n_days},
            "bear": {sharpe, ic, ann_ret, mdd, n_days},
            "sideways": {sharpe, ic, ann_ret, mdd, n_days},
            "volatile": {sharpe, ic, ann_ret, mdd, n_days},
            "regime_consistency": float,
            "survival_score": float,
        }
        """
        if cs_df is None:
            cs_df = EvaluationPipeline._load_cs_data()
        if label_df is None:
            label_df = EvaluationPipeline._load_label_data()

        regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)
        if not regime_map:
            logger.warning("No regime map available")
            return cls._empty_result()

        regime_dfs = cls._split_by_regime(cs_df, regime_map)

        results = {}
        for regime_name, regime_cs in regime_dfs.items():
            if regime_cs.is_empty() or regime_cs["date"].n_unique() < 20:
                results[regime_name] = cls._empty_regime_result(regime_name)
                continue

            replay_result = PortfolioReplay.replay(regime_cs, genome, label_df)
            stats = cls._extract_stats(replay_result, regime_cs)
            stats["n_days"] = regime_cs["date"].n_unique()
            results[regime_name] = stats

        overall = PortfolioReplay.replay(cs_df, genome, label_df)
        results["overall"] = cls._extract_stats(overall, cs_df)

        results["regime_consistency"] = cls._compute_regime_consistency(results)
        results["survival_score"] = cls._compute_survival_score(results)

        cls._log_results(results, genome.genome_id)
        return results

    @classmethod
    def _split_by_regime(cls, cs_df: pl.DataFrame,
                          regime_map: Dict[str, str]) -> Dict[str, pl.DataFrame]:
        """按regime拆分CS数据"""
        splits = {}
        for regime in RegimeMap.REGIME_TYPES:
            dates = [d for d, r in regime_map.items() if r == regime]
            if dates:
                regime_cs = cs_df.filter(pl.col("date").cast(pl.Utf8).is_in(dates))
                splits[regime] = regime_cs
            else:
                splits[regime] = pl.DataFrame()
        return splits

    @classmethod
    def _extract_stats(cls, replay_result: Dict, cs_df: pl.DataFrame) -> Dict:
        """从replay结果提取统计"""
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
    def _compute_regime_consistency(cls, results: Dict) -> float:
        """计算regime一致性: 1 - std(sharpes) / mean(|sharpes|)"""
        sharpes = []
        for regime in RegimeMap.REGIME_TYPES:
            if regime in results and isinstance(results[regime], dict):
                s = results[regime].get("sharpe", 0.0)
                sharpes.append(s)

        if len(sharpes) < 2:
            return 0.0

        sharpes_arr = np.array(sharpes)
        mean_abs = float(np.mean(np.abs(sharpes_arr)))
        if mean_abs < 0.01:
            return 0.0

        consistency = 1.0 - float(np.std(sharpes_arr)) / mean_abs
        return round(max(0.0, consistency), 4)

    @classmethod
    def _compute_survival_score(cls, results: Dict) -> float:
        """计算生存性评分: 所有regime中Sharpe都>0的比例 + 最差regime的Sharpe"""
        sharpes = []
        for regime in RegimeMap.REGIME_TYPES:
            if regime in results and isinstance(results[regime], dict):
                sharpes.append(results[regime].get("sharpe", 0.0))

        if not sharpes:
            return 0.0

        survival_count = sum(1 for s in sharpes if s > 0)
        survival_ratio = survival_count / len(sharpes)
        min_sharpe = min(sharpes)

        score = survival_ratio * 0.6 + min(1.0, max(0.0, min_sharpe / 3.0)) * 0.4
        return round(score, 4)

    @classmethod
    def _empty_result(cls) -> Dict:
        return {
            "overall": {"sharpe": 0.0, "ic": 0.0, "ann_ret": 0.0, "mdd": 0.0},
            "regime_consistency": 0.0,
            "survival_score": 0.0,
        }

    @classmethod
    def _empty_regime_result(cls, regime: str) -> Dict:
        return {"sharpe": 0.0, "ic": 0.0, "ann_ret": 0.0, "mdd": 0.0, "n_days": 0}

    @classmethod
    def _log_results(cls, results: Dict, genome_id: str):
        """打印压力测试结果"""
        logger.info(f"=== Regime Stress Test: {genome_id} ===")
        for regime in ["overall"] + RegimeMap.REGIME_TYPES:
            if regime in results and isinstance(results[regime], dict):
                r = results[regime]
                n_days = r.get("n_days", "")
                suffix = f" ({n_days}d)" if n_days else ""
                logger.info(
                    f"  {regime:>10}: sharpe={r.get('sharpe', 0):6.2f} "
                    f"ic={r.get('ic', 0):7.4f} "
                    f"ann_ret={r.get('ann_ret', 0):7.4f} "
                    f"mdd={r.get('mdd', 0):6.4f}{suffix}"
                )
        logger.info(f"  {'consistency':>10}: {results.get('regime_consistency', 0):.4f}")
        logger.info(f"  {'survival':>10}: {results.get('survival_score', 0):.4f}")
