import json
import polars as pl
from typing import Dict, List, Any
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("regime_learner", "trainhub")


class RegimeLearner:

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.regimes = ["TREND", "RANGE", "HIGH_VOL"]

    def fit(
        self,
        df: pl.DataFrame,
        factor_cols: List[str],
        label_col: str = "future_return",
    ) -> List[Dict[str, Any]]:
        if "regime" not in df.columns:
            logger.error("DataFrame must contain 'regime' column")
            return []

        if label_col not in df.columns:
            logger.error(f"Label column '{label_col}' not found")
            return []

        results = []

        for regime in self.regimes:
            logger.info(f"Learning regime: {regime}")

            sub = df.filter(pl.col("regime") == regime)

            if len(sub) == 0:
                logger.warning(f"No data for regime: {regime}")
                results.append({
                    "regime": regime,
                    "weights": {},
                    "ic_mean": 0.0,
                    "ic_std": 0.0,
                    "n_samples": 0,
                })
                continue

            weights = {}
            ic_values = []

            for col in factor_cols:
                if col not in sub.columns:
                    continue

                ic = self._calculate_ic_for_regime(sub, col, label_col)
                weights[col] = ic if ic is not None else 0.0
                if ic is not None:
                    ic_values.append(ic)

            ic_mean = sum(ic_values) / len(ic_values) if ic_values else 0.0
            ic_std = (sum((x - ic_mean) ** 2 for x in ic_values) / len(ic_values)) ** 0.5 if ic_values else 0.0

            results.append({
                "regime": regime,
                "weights": weights,
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "n_samples": len(sub),
            })

            logger.info(f"  {regime}: IC_mean={ic_mean:.4f}, IC_std={ic_std:.4f}, samples={len(sub):,}")

        return results

    def _calculate_ic_for_regime(self, df: pl.DataFrame, factor_col: str, label_col: str) -> float:
        try:
            ic_by_date = (
                df.group_by("date")
                .agg([
                    pl.corr(factor_col, label_col).alias("ic")
                ])
            )

            valid_ic = ic_by_date.filter(
                pl.col("ic").is_not_nan() & pl.col("ic").is_not_null()
            )

            if len(valid_ic) == 0:
                return 0.0

            return valid_ic.select(pl.col("ic").mean()).item()

        except Exception as e:
            logger.debug(f"Failed to calculate IC for {factor_col}: {e}")
            return 0.0

    def get_weight_map(self, regime_weights: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        return {
            r["regime"]: r["weights"]
            for r in regime_weights
        }

    def save_weights(self, regime_weights: List[Dict[str, Any]], subdir: str = "production", filename: str = "regime_weights.json"):
        weight_map = self.get_weight_map(regime_weights)
        path = PathGuard.get_model_path(subdir, filename)
        PathGuard.ensure_dir(path.parent)

        json_str = json.dumps(weight_map, ensure_ascii=False, indent=2)
        path.write_text(json_str, encoding="utf-8")
        logger.info(f"Regime weights saved to {path}")

    def load_weights(self, subdir: str = "production", filename: str = "regime_weights.json") -> List[Dict[str, Any]]:
        path = PathGuard.get_model_path(subdir, filename)
        if not PathGuard.exists(path):
            logger.error(f"Weights file not found: {path}")
            return []

        json_str = path.read_text(encoding="utf-8")
        weight_map = json.loads(json_str)

        results = []
        for regime, weights in weight_map.items():
            results.append({
                "regime": regime,
                "weights": weights,
            })

        logger.info(f"Regime weights loaded from {path}")
        return results
