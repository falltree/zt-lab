import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger

logger = Logger.get_logger("prediction_blender", "trainhub")

REGIME_WEIGHTS = {
    "bear": {"horizon": 0.20, "regime": 0.45, "base": 0.35},
    "sideways": {"horizon": 0.25, "regime": 0.35, "base": 0.40},
    "bull": {"horizon": 0.20, "regime": 0.45, "base": 0.35},
}

DEFAULT_WEIGHTS = {"horizon": 0.35, "regime": 0.35, "base": 0.30}


class PredictionBlender:

    def __init__(self, regime_col: str = "regime_trend"):
        self.regime_col = regime_col
        self.custom_weights: Optional[Dict[str, Dict[str, float]]] = None

    def blend(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
        regime_aware: bool = True,
    ) -> pl.DataFrame:
        if not predictions:
            logger.error("No predictions to blend")
            return df

        model_names = list(predictions.keys())
        logger.info(f"Blending {len(model_names)} model predictions")

        if regime_aware and self.regime_col in df.columns:
            blended = self._blend_regime_aware(df, predictions)
        else:
            blended = self._blend_equal(predictions)

        if "score" in df.columns:
            df = df.drop("score")
        df = df.with_columns(pl.Series("score", blended))

        return df

    def _blend_regime_aware(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
    ) -> np.ndarray:
        regime_values = df[self.regime_col].to_numpy()
        n = len(df)

        blended = np.zeros(n)

        regime_name_map = {0: "bear", 1: "sideways", 2: "bull"}

        for rv in np.unique(regime_values[~np.isnan(regime_values)]):
            rv = int(rv)
            name = regime_name_map.get(rv, f"regime_{rv}")
            mask = regime_values == rv

            weights = self._get_regime_weights(name, predictions.keys())

            for model_name, scores in predictions.items():
                w = weights.get(model_name, 0)
                blended[mask] += w * scores[mask]

        nan_mask = np.isnan(regime_values)
        if nan_mask.any():
            for model_name, scores in predictions.items():
                w = DEFAULT_WEIGHTS.get(model_name, 1.0 / len(predictions))
                blended[nan_mask] += w * scores[nan_mask]

        return blended

    def _blend_equal(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        n_models = len(predictions)
        blended = np.zeros(len(list(predictions.values())[0]))
        for scores in predictions.values():
            blended += scores / n_models
        return blended

    def _get_regime_weights(self, regime_name: str, available_models) -> Dict[str, float]:
        if self.custom_weights and regime_name in self.custom_weights:
            weights = self.custom_weights[regime_name]
        else:
            weights = REGIME_WEIGHTS.get(regime_name, DEFAULT_WEIGHTS)

        filtered = {}
        for model_name in available_models:
            if model_name in weights:
                filtered[model_name] = weights[model_name]
            else:
                for key in weights:
                    if key in model_name:
                        filtered[model_name] = weights[key]
                        break

        if not filtered:
            n = len(list(available_models))
            filtered = {m: 1.0 / n for m in available_models}

        total = sum(filtered.values())
        if total > 0:
            filtered = {k: v / total for k, v in filtered.items()}

        return filtered

    def compute_optimal_weights(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
        return_col: str = "excess_return_5d",
    ) -> Dict[str, float]:
        if return_col not in df.columns:
            return {k: 1.0 / len(predictions) for k in predictions}

        actual = df[return_col].to_numpy()
        model_names = list(predictions.keys())
        n_models = len(model_names)

        best_ic = -1
        best_weights = {k: 1.0 / n_models for k in model_names}

        for w1 in np.arange(0.1, 0.9, 0.1):
            for w2 in np.arange(0.1, 0.9 - w1, 0.1):
                weights = [w1, w2]
                if n_models > 2:
                    weights.append(max(0.01, 1.0 - w1 - w2))
                else:
                    weights[1] = 1.0 - w1

                blended = np.zeros(len(actual))
                for i, name in enumerate(model_names[:len(weights)]):
                    blended += weights[i] * predictions[name]

                valid = np.isfinite(blended) & np.isfinite(actual)
                if valid.sum() < 100:
                    continue

                from scipy.stats import spearmanr
                ic, _ = spearmanr(blended[valid], actual[valid])

                if abs(ic) > best_ic:
                    best_ic = abs(ic)
                    best_weights = {name: w for name, w in zip(model_names, weights)}

        logger.info(f"Optimal blend weights (IC={best_ic:.4f}): {best_weights}")
        return best_weights

    def print_blend_report(
        self,
        df: pl.DataFrame,
        predictions: Dict[str, np.ndarray],
        return_col: str = "excess_return_5d",
    ):
        if return_col not in df.columns:
            return

        actual = df[return_col].to_numpy()

        print("\n" + "=" * 70)
        print("Prediction Blend Report")
        print("=" * 70)

        for name, scores in predictions.items():
            valid = np.isfinite(scores) & np.isfinite(actual)
            if valid.sum() < 100:
                continue
            from scipy.stats import spearmanr
            ic, _ = spearmanr(scores[valid], actual[valid])
            print(f"  {name:<30} IC={ic:>8.4f}")

        blended = self._blend_equal(predictions)
        valid = np.isfinite(blended) & np.isfinite(actual)
        if valid.sum() >= 100:
            from scipy.stats import spearmanr
            ic, _ = spearmanr(blended[valid], actual[valid])
            print(f"  {'Equal Blend':<30} IC={ic:>8.4f}")

        print("=" * 70)
