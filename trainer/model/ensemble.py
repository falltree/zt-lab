import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.model.lgb_ranker import LGBRanker
from trainer.model.rank_label import RankLabel

logger = Logger.get_logger("ensemble", "trainhub")


class EnsembleRanker:

    def __init__(self):
        self.models: Dict[str, LGBRanker] = {}
        self.weights: Dict[str, float] = {}
        self.regime_models: Dict[str, LGBRanker] = {}
        self.regime_weights: Dict[str, float] = {}

    def train_ensemble(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        label_col: str = "rank_bin",
        group_col: str = "date",
        split_date=None,
    ) -> Dict[str, Dict]:
        if split_date is None:
            dates = sorted(df["date"].unique().to_list())
            n = len(dates)
            split_date = dates[int(n * 0.8)]

        train_df = df.filter(pl.col("date") < split_date)
        valid_df = df.filter(pl.col("date") >= split_date)

        configs = {
            "short_term": {
                "num_boost_round": 100,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "feature_fraction": 0.6,
            },
            "mid_term": {
                "num_boost_round": 150,
                "learning_rate": 0.03,
                "num_leaves": 63,
                "feature_fraction": 0.7,
            },
            "full_feature": {
                "num_boost_round": 200,
                "learning_rate": 0.02,
                "num_leaves": 127,
                "feature_fraction": 0.8,
            },
        }

        results = {}
        for name, cfg in configs.items():
            logger.info(f"Training ensemble member: {name}")
            ranker = LGBRanker(
                num_boost_round=cfg["num_boost_round"],
                learning_rate=cfg["learning_rate"],
                num_leaves=cfg["num_leaves"],
                feature_fraction=cfg["feature_fraction"],
            )
            ranker.fit(train_df, label_col=label_col, feature_cols=feature_cols, valid_sets=valid_df, group_col=group_col)
            self.models[name] = ranker
            results[name] = {"status": "trained"}

        for name in self.models:
            self.weights[name] = 1.0 / len(self.models)

        logger.info(f"Ensemble trained: {len(self.models)} models, weights: {self.weights}")
        return results

    def train_regime_models(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        label_col: str = "rank_bin",
        regime_col: str = "regime_trend",
    ) -> Dict[str, Dict]:
        if regime_col not in df.columns:
            logger.warning(f"Regime column '{regime_col}' not found, skipping regime models")
            return {}

        regime_values = df[regime_col].unique().drop_nulls().sort().to_list()
        logger.info(f"Training regime-specific models for {len(regime_values)} regimes: {regime_values}")

        results = {}
        regime_names = {0: "bear", 1: "sideways", 2: "bull"}

        for rv in regime_values:
            regime_df = df.filter(pl.col(regime_col) == rv)
            if len(regime_df) < 500:
                logger.info(f"  Skipping regime {rv}: only {len(regime_df)} samples")
                continue

            name = regime_names.get(rv, f"regime_{rv}")
            logger.info(f"  Training regime model: {name} ({len(regime_df)} samples)")

            ranker = LGBRanker(
                num_boost_round=100,
                learning_rate=0.03,
                num_leaves=31,
                feature_fraction=0.7,
            )
            ranker.fit(regime_df, label_col=label_col, feature_cols=feature_cols)
            self.regime_models[name] = ranker
            results[name] = {"status": "trained", "samples": len(regime_df)}

        for name in self.regime_models:
            self.regime_weights[name] = 1.0 / max(len(self.regime_models), 1)

        logger.info(f"Regime models trained: {len(self.regime_models)}")
        return results

    def predict(self, df: pl.DataFrame, regime_col: str = "regime_trend") -> pl.DataFrame:
        if not self.models and not self.regime_models:
            logger.error("No models in ensemble")
            return df

        if self.regime_models and regime_col in df.columns:
            return self._predict_regime(df, regime_col)

        return self._predict_weighted(df)

    def _predict_weighted(self, df: pl.DataFrame) -> pl.DataFrame:
        if not self.models:
            return df

        predictions = {}
        for name, ranker in self.models.items():
            pred = ranker.predict(df)
            if "score" in pred.columns:
                predictions[name] = pred["score"].to_numpy()

        if not predictions:
            return df

        weighted = np.zeros_like(list(predictions.values())[0])
        for name, scores in predictions.items():
            w = self.weights.get(name, 0.0)
            weighted += w * scores

        if "score" in df.columns:
            df = df.drop("score")
        df = df.with_columns(pl.Series("score", weighted))

        return df

    def _predict_regime(self, df: pl.DataFrame, regime_col: str) -> pl.DataFrame:
        regime_names = {0: "bear", 1: "sideways", 2: "bull"}

        all_scores = np.full(len(df), np.nan)

        for rv, name in regime_names.items():
            if name not in self.regime_models:
                continue

            mask = df[regime_col] == rv
            if mask.sum() == 0:
                continue

            regime_df = df.filter(mask)
            pred = self.regime_models[name].predict(regime_df)

            if "score" in pred.columns:
                indices = np.where(mask.to_numpy())[0]
                all_scores[indices] = pred["score"].to_numpy()

        nan_mask = np.isnan(all_scores)
        if nan_mask.any() and self.models:
            fallback = self._predict_weighted(df)
            if "score" in fallback.columns:
                all_scores[nan_mask] = fallback["score"].to_numpy()[nan_mask]

        if "score" in df.columns:
            df = df.drop("score")
        df = df.with_columns(pl.Series("score", all_scores))

        return df

    def save_ensemble(self, subdir: str = "production"):
        for name, ranker in self.models.items():
            ranker.save_model(subdir, f"ensemble_{name}.txt")

        for name, ranker in self.regime_models.items():
            ranker.save_model(subdir, f"regime_{name}.txt")

        meta_path = PathGuard.get_model_path(subdir, "ensemble_weights.txt")
        PathGuard.ensure_dir(meta_path.parent)
        lines = []
        for k, v in self.weights.items():
            lines.append(f"model:{k}:{v}")
        for k, v in self.regime_weights.items():
            lines.append(f"regime:{k}:{v}")
        meta_path.write_text("\n".join(lines))
        logger.info(f"Ensemble saved: {len(self.models)} models + {len(self.regime_models)} regime models")

    def load_ensemble(self, subdir: str = "production"):
        meta_path = PathGuard.get_model_path(subdir, "ensemble_weights.txt")
        if meta_path.exists():
            lines = meta_path.read_text().strip().split("\n")
            for line in lines:
                parts = line.split(":")
                if len(parts) == 3:
                    prefix, name, weight = parts
                    if prefix == "model":
                        self.weights[name] = float(weight)
                    elif prefix == "regime":
                        self.regime_weights[name] = float(weight)

        for name in self.weights:
            model_path = PathGuard.get_model_path(subdir, f"ensemble_{name}.txt")
            if model_path.exists():
                ranker = LGBRanker()
                ranker.load_model(subdir, f"ensemble_{name}.txt")
                self.models[name] = ranker

        for name in self.regime_weights:
            model_path = PathGuard.get_model_path(subdir, f"regime_{name}.txt")
            if model_path.exists():
                ranker = LGBRanker()
                ranker.load_model(subdir, f"regime_{name}.txt")
                self.regime_models[name] = ranker

        logger.info(f"Ensemble loaded: {len(self.models)} models + {len(self.regime_models)} regime models")
