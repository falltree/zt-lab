import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("prediction_stability", "trainhub")


class PredictionStability:

    def __init__(
        self,
        min_rank_stability: float = 0.6,
        min_score_stability: float = 0.5,
        lookback_days: int = 5,
    ):
        self.min_rank_stability = min_rank_stability
        self.min_score_stability = min_score_stability
        self.lookback_days = lookback_days

    def filter_stable_predictions(
        self,
        current_pred: pl.DataFrame,
        historical_preds: List[pl.DataFrame],
        top_n: int = 20,
    ) -> pl.DataFrame:
        if current_pred.is_empty():
            return current_pred

        if not historical_preds:
            logger.info("  No historical predictions, returning unfiltered")
            return current_pred

        symbol = "symbol"
        score_col = "score"

        current_scores = {}
        for row in current_pred.iter_rows(named=True):
            current_scores[row[symbol]] = row.get(score_col, 0)

        current_symbols = set(current_scores.keys())
        rank_history: Dict[str, List[int]] = {s: [] for s in current_symbols}
        score_history: Dict[str, List[float]] = {s: [] for s in current_symbols}

        for hist_pred in historical_preds:
            if hist_pred.is_empty():
                continue

            hist_sorted = hist_pred.sort(score_col, descending=True)
            hist_ranks = {}
            for i, row in enumerate(hist_sorted.iter_rows(named=True)):
                sym = row[symbol]
                if sym in current_symbols:
                    hist_ranks[sym] = i + 1
                    score_history[sym].append(row.get(score_col, 0))

            for sym in current_symbols:
                rank_history[sym].append(hist_ranks.get(sym, len(hist_sorted) + 1))

        stability_metrics = {}
        for sym in current_symbols:
            ranks = rank_history[sym]
            scores = score_history[sym]

            rank_stab = self._compute_rank_stability(ranks, len(current_pred))
            score_stab = self._compute_score_stability(scores)

            stability_metrics[sym] = {
                "rank_stability": rank_stab,
                "score_stability": score_stab,
                "avg_rank": float(np.mean(ranks)) if ranks else 999,
                "rank_std": float(np.std(ranks)) if ranks else 999,
            }

        stable_symbols = []
        for sym, metrics in stability_metrics.items():
            if metrics["rank_stability"] >= self.min_rank_stability:
                stable_symbols.append(sym)

        filtered = current_pred.filter(pl.col(symbol).is_in(stable_symbols))

        if len(filtered) < top_n:
            remaining = current_pred.filter(~pl.col(symbol).is_in(stable_symbols))
            remaining = remaining.sort(score_col, descending=True)
            n_need = top_n - len(filtered)
            if n_need > 0 and not remaining.is_empty():
                filtered = pl.concat([filtered, remaining.head(n_need)])

        filtered = filtered.sort(score_col, descending=True).head(top_n)

        n_stable = len(stable_symbols)
        n_total = len(current_scores)
        logger.info(f"  Prediction stability: {n_stable}/{n_total} symbols stable, "
                     f"filtered to {len(filtered)} top predictions")

        return filtered

    def compute_stability_scores(
        self,
        current_pred: pl.DataFrame,
        historical_preds: List[pl.DataFrame],
    ) -> pl.DataFrame:
        if current_pred.is_empty() or not historical_preds:
            if "stability_score" not in current_pred.columns:
                current_pred = current_pred.with_columns(pl.lit(1.0).alias("stability_score"))
            return current_pred

        symbol = "symbol"
        score_col = "score"
        current_symbols = set(current_pred[symbol].to_list())

        rank_history: Dict[str, List[int]] = {s: [] for s in current_symbols}
        score_history: Dict[str, List[float]] = {s: [] for s in current_symbols}

        for hist_pred in historical_preds:
            if hist_pred.is_empty():
                continue
            hist_sorted = hist_pred.sort(score_col, descending=True)
            hist_ranks = {}
            for i, row in enumerate(hist_sorted.iter_rows(named=True)):
                sym = row[symbol]
                if sym in current_symbols:
                    hist_ranks[sym] = i + 1
                    score_history[sym].append(row.get(score_col, 0))

            for sym in current_symbols:
                rank_history[sym].append(hist_ranks.get(sym, len(hist_sorted) + 1))

        stability_scores = []
        for row in current_pred.iter_rows(named=True):
            sym = row[symbol]
            ranks = rank_history.get(sym, [])
            scores = score_history.get(sym, [])

            rank_stab = self._compute_rank_stability(ranks, len(current_pred))
            score_stab = self._compute_score_stability(scores)

            combined = 0.6 * rank_stab + 0.4 * score_stab
            stability_scores.append(round(combined, 4))

        return current_pred.with_columns(pl.Series("stability_score", stability_scores))

    def _compute_rank_stability(self, ranks: List[int], total_stocks: int) -> float:
        if not ranks:
            return 0.0

        if len(ranks) < 2:
            return 1.0

        rank_arr = np.array(ranks, dtype=float)
        rank_std = np.std(rank_arr)
        max_std = total_stocks / 2.0

        return max(0.0, 1.0 - rank_std / (max_std + 1e-10))

    def _compute_score_stability(self, scores: List[float]) -> float:
        if not scores:
            return 0.0

        if len(scores) < 2:
            return 1.0

        score_arr = np.array(scores, dtype=float)
        score_mean = np.mean(np.abs(score_arr))
        if score_mean < 1e-10:
            return 1.0

        cv = np.std(score_arr) / (score_mean + 1e-10)
        return max(0.0, 1.0 - cv)

    def load_historical_predictions(self, n_days: int = 5) -> List[pl.DataFrame]:
        preds = []
        pred_dir = PathGuard.get_project_root() / "storage" / "predictions"

        if not pred_dir.exists():
            return preds

        date_dirs = sorted([d for d in pred_dir.iterdir() if d.is_dir()], reverse=True)

        for d_dir in date_dirs[:n_days]:
            top20_path = d_dir / "top20.parquet"
            if top20_path.exists():
                try:
                    df = PathGuard.read_parquet(top20_path)
                    if not df.is_empty():
                        preds.append(df)
                except Exception:
                    continue

        logger.info(f"  Loaded {len(preds)} historical predictions")
        return preds
