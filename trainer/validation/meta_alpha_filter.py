import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.logger import Logger
from trainer.research.research_cache import ResearchCache

logger = Logger.get_logger("meta_alpha_filter", "trainhub")

REGIME_NAMES = {0: "bear", 1: "sideways", 2: "bull"}


class MetaAlphaFilter:

    def __init__(
        self,
        regime_col: str = "regime_trend",
        return_col: str = "excess_return_5d",
        min_confidence: float = 0.3,
        ic_window: int = 20,
    ):
        self.regime_col = regime_col
        self.return_col = return_col
        self.min_confidence = min_confidence
        self.ic_window = ic_window

    def filter_predictions(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
    ) -> Tuple[pl.DataFrame, Dict]:
        if "score" in df.columns:
            df = df.drop("score")

        confidence = self._compute_confidence(df, predictions)

        df = df.with_columns(pl.Series("meta_confidence", confidence))

        ensemble_score = self._weighted_ensemble(df, predictions, confidence)

        df = df.with_columns(pl.Series("score", ensemble_score))

        trade_decision = self._trade_decision(df, confidence)

        report = {
            "confidence_stats": {
                "mean": float(np.mean(confidence)),
                "std": float(np.std(confidence)),
                "min": float(np.min(confidence)),
                "tradeable_ratio": float(np.mean(confidence >= self.min_confidence)),
            },
            "trade_decision": trade_decision,
        }

        self._print_report(report, df)
        return df, report

    def _compute_confidence(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
    ) -> np.ndarray:
        n = len(df)
        confidence = np.ones(n)

        model_scores = list(predictions.values())
        if len(model_scores) >= 2:
            score_matrix = np.column_stack(model_scores)
            score_std = np.std(score_matrix, axis=1)
            score_std_norm = score_std / (np.max(score_std) + 1e-10)
            confidence *= (1.0 - 0.5 * score_std_norm)

        if self.regime_col in df.columns:
            regime_values = df[self.regime_col].to_numpy()
            regime_stability = self._compute_regime_stability(df)
            for rv, stability in regime_stability.items():
                mask = regime_values == rv
                confidence[mask] *= stability

        actual_return_col = self.return_col
        if actual_return_col not in df.columns:
            actual_return_col = "future_return"
        if actual_return_col in df.columns and model_scores:
            base_scores = model_scores[0]
            recent_ic = self._compute_recent_ic_with_scores(df, base_scores, actual_return_col)
            if recent_ic is not None:
                ic_confidence = min(1.0, abs(recent_ic) * 20)
                confidence *= ic_confidence

        confidence = np.clip(confidence, 0.0, 1.0)
        return confidence

    def _compute_regime_stability(self, df: pl.DataFrame) -> Dict[int, float]:
        if self.regime_col not in df.columns or "date" not in df.columns:
            return {}

        dates = sorted(df["date"].unique().to_list())
        if len(dates) < 10:
            return {rv: 0.5 for rv in REGIME_NAMES}

        regime_transitions = {}
        for rv in REGIME_NAMES:
            regime_df = df.filter(pl.col(self.regime_col) == rv)
            if len(regime_df) < 50:
                regime_transitions[rv] = 0.3
                continue

            regime_dates = sorted(regime_df["date"].unique().to_list())
            n_regime_days = len(regime_dates)
            total_days = len(dates)
            ratio = n_regime_days / total_days

            if ratio < 0.05:
                regime_transitions[rv] = 0.3
            elif ratio < 0.15:
                regime_transitions[rv] = 0.6
            else:
                regime_transitions[rv] = 0.9

        return regime_transitions

    def _compute_recent_ic_with_scores(
        self,
        df: pl.DataFrame,
        scores: np.ndarray,
        return_col: str,
    ) -> Optional[float]:
        if "date" not in df.columns or return_col not in df.columns:
            return None

        dates = sorted(df["date"].unique().to_list())
        if len(dates) < self.ic_window:
            return None

        recent_dates = dates[-self.ic_window:]

        df = df.with_columns([
            pl.Series("_scores", scores),
            pl.col(return_col).rank(method="average").over("date").alias("_r_rank"),
        ])
        df = df.with_columns(
            pl.col("_scores").rank(method="average").over("date").alias("_s_rank")
        )

        recent_df = df.filter(pl.col("date").is_in(set(recent_dates)))

        daily_ics = []
        for d in recent_dates:
            day_df = recent_df.filter(pl.col("date") == d)
            x = day_df["_s_rank"].to_numpy().astype(np.float64)
            y = day_df["_r_rank"].to_numpy().astype(np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.sum() < 30:
                continue
            x, y = x[valid], y[valid]
            x_dm = x - x.mean()
            y_dm = y - y.mean()
            denom = np.sqrt(np.dot(x_dm, x_dm) * np.dot(y_dm, y_dm))
            if denom < 1e-10:
                continue
            corr = np.dot(x_dm, y_dm) / denom
            if np.isfinite(corr):
                daily_ics.append(corr)

        if not daily_ics:
            return None

        return float(np.mean(daily_ics))

    def _compute_recent_ic(
        self,
        df: pl.DataFrame,
        return_col: str,
    ) -> Optional[float]:
        if "date" not in df.columns or return_col not in df.columns:
            return None

        dates = sorted(df["date"].unique().to_list())
        if len(dates) < self.ic_window:
            return None

        recent_dates = dates[-self.ic_window:]
        recent_df = df.filter(pl.col("date").is_in(set(recent_dates)))

        if "score" not in recent_df.columns:
            return None

        ic_mean, _ = ResearchCache.vectorized_score_ic(
            recent_df, "score", return_col, min_stocks=30
        )
        return ic_mean if ic_mean != 0.0 else None

    def _weighted_ensemble(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
        confidence: np.ndarray,
    ) -> np.ndarray:
        n = len(df)
        weighted_score = np.zeros(n)

        for model_name, scores in predictions.items():
            weighted_score += scores

        if predictions:
            weighted_score /= len(predictions)

        weighted_score *= confidence

        return weighted_score

    def _trade_decision(
        self,
        df: pl.DataFrame,
        confidence: np.ndarray,
    ) -> Dict:
        latest_dates = sorted(df["date"].unique().to_list())
        if not latest_dates:
            return {"should_trade": False, "reason": "no data"}

        latest_date = latest_dates[-1]
        latest_mask = df["date"] == latest_date
        latest_confidence = confidence[latest_mask.to_numpy()]

        mean_conf = float(np.mean(latest_confidence))
        tradeable_pct = float(np.mean(latest_confidence >= self.min_confidence))

        should_trade = mean_conf >= self.min_confidence and tradeable_pct >= 0.3

        regime_name = "unknown"
        if self.regime_col in df.columns:
            latest_df = df.filter(latest_mask)
            regime_val = latest_df[self.regime_col].mode().to_list()
            if regime_val:
                regime_name = REGIME_NAMES.get(regime_val[0], "unknown")

        return {
            "should_trade": should_trade,
            "mean_confidence": mean_conf,
            "tradeable_pct": tradeable_pct,
            "regime": regime_name,
            "reason": "" if should_trade else f"low confidence ({mean_conf:.2f})",
        }

    def _print_report(self, report: Dict, df: pl.DataFrame):
        print("\n" + "=" * 70)
        print("Meta-Alpha Confidence Filter Report")
        print("=" * 70)

        stats = report.get("confidence_stats", {})
        print(f"  Confidence mean:   {stats.get('mean', 0):.3f}")
        print(f"  Confidence std:    {stats.get('std', 0):.3f}")
        print(f"  Tradeable ratio:   {stats.get('tradeable_ratio', 0):.1%}")

        trade = report.get("trade_decision", {})
        print(f"\n  Trade Decision:")
        print(f"    Should trade:    {'YES' if trade.get('should_trade', False) else 'NO'}")
        print(f"    Mean confidence: {trade.get('mean_confidence', 0):.3f}")
        print(f"    Tradeable %:     {trade.get('tradeable_pct', 0):.1%}")
        print(f"    Current regime:  {trade.get('regime', 'unknown')}")
        if trade.get("reason"):
            print(f"    Reason:          {trade['reason']}")

        if "meta_confidence" in df.columns and "score" in df.columns:
            latest_date = df["date"].max()
            latest_df = df.filter(pl.col("date") == latest_date)
            if len(latest_df) > 0:
                top20 = latest_df.sort("score", descending=True).head(20)
                avg_conf = float(top20["meta_confidence"].mean())
                print(f"\n  Top20 avg confidence: {avg_conf:.3f}")

        print("=" * 70)
