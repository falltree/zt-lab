import gc
import polars as pl
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("lgb_ranker", "trainhub")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    logger.warning("LightGBM not installed")
    LGB_AVAILABLE = False


class LGBRanker:

    def __init__(
        self,
        objective: str = "lambdarank",
        learning_rate: float = 0.02,
        num_boost_round: int = 600,
        num_leaves: int = 31,
        max_depth: int = 5,
        min_data_in_leaf: int = 100,
        feature_fraction: float = 0.6,
        bagging_fraction: float = 0.7,
        bagging_freq: int = 5,
        early_stopping_rounds: int = 50,
        label_col: str = "label_rank_bin",
        lambda_l1: float = 0.5,
        lambda_l2: float = 2.0,
        min_gain_to_split: float = 0.5,
        max_bin: int = 128,
        path_smooth: float = 5.0,
    ):
        self.objective = objective
        self.learning_rate = learning_rate
        self.num_boost_round = num_boost_round
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_data_in_leaf = min_data_in_leaf
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.bagging_freq = bagging_freq
        self.early_stopping_rounds = early_stopping_rounds
        self.label_col = label_col
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.min_gain_to_split = min_gain_to_split
        self.max_bin = max_bin
        self.path_smooth = path_smooth

        self.model = None
        self.selected_features: Optional[List[str]] = None
        self.feature_importance: Optional[Dict[str, float]] = None

    def fit(
        self,
        df: pl.DataFrame,
        valid_sets: Optional[pl.DataFrame] = None,
        feature_cols: Optional[List[str]] = None,
        label_col: Optional[str] = None,
        group_col: str = "date",
    ) -> Dict[str, float]:
        if not LGB_AVAILABLE:
            raise ImportError("LightGBM is required")

        if feature_cols is None:
            feature_cols = self._auto_detect_features(df)

        if label_col is None:
            label_col = self._detect_label_col(df)

        self.selected_features = feature_cols
        logger.info(f"Training with {len(feature_cols)} features, label={label_col}")

        X_train = df.select(feature_cols).fill_null(0).to_numpy()
        y_train = df.select(label_col).fill_null(0).to_numpy().flatten().astype(np.int32)

        train_groups = _compute_groups(df, group_col)

        train_data = lgb.Dataset(
            X_train,
            label=y_train,
            group=train_groups,
            free_raw_data=True,
        )
        del X_train, y_train

        valid_data = None
        if valid_sets is not None:
            X_valid = valid_sets.select(feature_cols).fill_null(0).to_numpy()
            y_valid = valid_sets.select(label_col).fill_null(0).to_numpy().flatten().astype(np.int32)
            valid_groups = _compute_groups(valid_sets, group_col)
            valid_data = lgb.Dataset(
                X_valid,
                label=y_valid,
                group=valid_groups,
                free_raw_data=True,
            )
            del X_valid, y_valid

        params = self._get_params()

        callbacks = []
        if valid_data is not None:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds))
            callbacks.append(lgb.log_evaluation(period=50))

            self.model = lgb.train(
                params,
                train_data,
                num_boost_round=self.num_boost_round,
                valid_sets=[train_data, valid_data],
                valid_names=["train", "valid"],
                callbacks=callbacks,
            )
        else:
            callbacks.append(lgb.log_evaluation(period=50))
            self.model = lgb.train(
                params,
                train_data,
                num_boost_round=self.num_boost_round,
                valid_sets=[train_data],
                valid_names=["train"],
                callbacks=callbacks,
            )

        self.feature_importance = dict(zip(
            feature_cols,
            self.model.feature_importance(importance_type="gain")
        ))

        best_iter = self.model.best_iteration if hasattr(self.model, 'best_iteration') else self.num_boost_round
        logger.info(f"LGB Ranker training completed, best_iteration={best_iter}")
        return self.feature_importance

    def fit_from_arrays(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_groups: List[int],
        feature_cols: List[str],
        X_valid: Optional[np.ndarray] = None,
        y_valid: Optional[np.ndarray] = None,
        valid_groups: Optional[List[int]] = None,
        init_model=None,
        num_boost_round: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> Dict[str, float]:
        if not LGB_AVAILABLE:
            raise ImportError("LightGBM is required")

        self.selected_features = feature_cols
        actual_rounds = num_boost_round or self.num_boost_round
        actual_lr = learning_rate or self.learning_rate

        if init_model is not None:
            logger.info(f"Warm start training: {len(feature_cols)} features, train={X_train.shape[0]:,}, "
                        f"rounds={actual_rounds}, lr={actual_lr}")
        else:
            logger.info(f"Training from arrays: {len(feature_cols)} features, train={X_train.shape[0]:,}")

        train_data = lgb.Dataset(
            X_train, label=y_train, group=train_groups, free_raw_data=True,
        )
        del X_train, y_train
        gc.collect()

        valid_data = None
        if X_valid is not None and y_valid is not None:
            valid_data = lgb.Dataset(
                X_valid, label=y_valid, group=valid_groups, free_raw_data=True,
            )
            del X_valid, y_valid
            gc.collect()

        params = self._get_params()
        if learning_rate is not None:
            params["learning_rate"] = learning_rate

        callbacks = []
        if valid_data is not None:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds))
            callbacks.append(lgb.log_evaluation(period=50))
            self.model = lgb.train(
                params, train_data,
                num_boost_round=actual_rounds,
                valid_sets=[train_data, valid_data],
                valid_names=["train", "valid"],
                callbacks=callbacks,
                init_model=init_model,
            )
        else:
            callbacks.append(lgb.log_evaluation(period=50))
            self.model = lgb.train(
                params, train_data,
                num_boost_round=actual_rounds,
                valid_sets=[train_data],
                valid_names=["train"],
                callbacks=callbacks,
                init_model=init_model,
            )

        self.feature_importance = dict(zip(
            feature_cols,
            self.model.feature_importance(importance_type="gain")
        ))
        best_iter = self.model.best_iteration if hasattr(self.model, 'best_iteration') else actual_rounds
        logger.info(f"LGB Ranker training completed, best_iteration={best_iter}")
        return self.feature_importance

    def fit_multi_horizon(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        horizons: List[str] = None,
        valid_sets: Optional[pl.DataFrame] = None,
        group_col: str = "date",
    ) -> Dict[str, "LGBRanker"]:
        if horizons is None:
            horizons = ["5d", "10d", "20d"]

        models = {}
        for horizon in horizons:
            bin_col = f"rank_bin_{horizon}"
            if bin_col not in df.columns:
                logger.warning(f"Label column {bin_col} not found, skipping horizon {horizon}")
                continue

            logger.info(f"\nTraining horizon={horizon}, label={bin_col}")
            ranker = LGBRanker(
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                max_depth=self.max_depth,
                min_data_in_leaf=self.min_data_in_leaf,
            )
            ranker.fit(
                df, valid_sets=valid_sets,
                feature_cols=feature_cols,
                label_col=bin_col,
                group_col=group_col,
            )
            models[horizon] = ranker

        logger.info(f"Multi-horizon training complete: {len(models)} models")
        return models

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        if self.model is None:
            raise ValueError("Model not trained yet")

        if self.selected_features is None:
            feature_cols = self._auto_detect_features(df)
        else:
            feature_cols = [c for c in self.selected_features if c in df.columns]

        X = df.select(feature_cols).fill_null(0).to_numpy()
        score = self.model.predict(X)

        return df.with_columns(pl.Series("score", score))

    def predict_top_n(self, df: pl.DataFrame, n: int = 20) -> pl.DataFrame:
        df_scored = self.predict(df)
        return (
            df_scored
            .sort("score", descending=True)
            .group_by("date")
            .head(n)
            .with_columns(pl.arange(1, n + 1).over("date").alias("rank"))
            .sort(["date", "rank"])
        )

    def save_model(self, subdir: str = "production", model_name: str = "model.txt"):
        if self.model is None:
            logger.error("No model to save")
            return

        model_path = PathGuard.get_model_path(subdir, model_name)
        PathGuard.ensure_dir(model_path.parent)
        self.model.save_model(str(model_path))

        if self.selected_features is not None:
            import json
            meta_path = model_path.with_suffix(".meta.json")
            meta = {"feature_cols": self.selected_features}
            PathGuard.write_bytes(meta_path, json.dumps(meta).encode("utf-8"))

        logger.info(f"Model saved to {model_path}")

    def load_model(self, subdir: str = "production", model_name: str = "model.txt"):
        if not LGB_AVAILABLE:
            raise ImportError("LightGBM is required")

        model_path = PathGuard.get_model_path(subdir, model_name)
        if not PathGuard.exists(model_path):
            logger.error(f"Model file not found: {model_path}")
            return

        self.model = lgb.Booster(model_file=str(model_path))

        meta_path = model_path.with_suffix(".meta.json")
        if PathGuard.exists(meta_path):
            import json
            meta = json.loads(PathGuard.read_bytes(meta_path).decode("utf-8"))
            self.selected_features = meta.get("feature_cols", None)
            logger.info(f"Model loaded from {model_path} with {len(self.selected_features)} features")
        else:
            logger.info(f"Model loaded from {model_path} (no feature metadata)")

    def get_feature_importance(self, top_n: int = 20) -> Dict[str, float]:
        if self.feature_importance is None:
            return {}

        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return dict(sorted_features[:top_n])

    def _get_params(self) -> Dict:
        params = {
            "objective": self.objective,
            "metric": "ndcg",
            "ndcg_at": "1,3,5,10",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "min_gain_to_split": self.min_gain_to_split,
            "max_bin": self.max_bin,
            "path_smooth": self.path_smooth,
            "verbosity": -1,
            "boosting_type": "gbdt",
            "label_gain": "0,1,2,3,4",
        }
        return params

    @staticmethod
    def _detect_label_col(df: pl.DataFrame) -> str:
        priority = [
            "label_rank_bin",
            "rank_bin_5d",
            "rank_bin",
            "excess_return_5d",
        ]
        for col in priority:
            if col in df.columns:
                return col
        return "rank_bin"

    @staticmethod
    def _auto_detect_features(df: pl.DataFrame) -> List[str]:
        exclude = {
            "symbol", "date", "close", "open", "high", "low", "volume", "amount",
            "future_return", "rank_label", "rank_label_norm", "rank_bin",
            "ym", "year", "month", "regime",
            "future_return_1d", "future_return_5d", "future_return_10d", "future_return_20d",
            "excess_return", "excess_return_1d", "excess_return_5d", "excess_return_10d", "excess_return_20d",
            "rank_1d", "rank_5d", "rank_10d", "rank_20d",
            "rank_1d_pct", "rank_5d_pct", "rank_10d_pct", "rank_20d_pct",
            "rank_bin_1d", "rank_bin_5d", "rank_bin_10d", "rank_bin_20d",
            "persist_5d", "persist_10d",
            "label_rank_bin", "label_rank", "label_rank_pct", "label_source",
        }
        feature_prefixes = (
            "m60_", "ev_", "cs_", "decay_", "inter_",
            "sig_", "fresh_", "combo_",
        )
        from trainer.loader import REGISTERED_FACTORS
        registered = set(REGISTERED_FACTORS)

        cols = []
        for c in df.columns:
            if c in exclude:
                continue
            if c in registered:
                cols.append(c)
            elif c.startswith(feature_prefixes):
                cols.append(c)
        return cols


def _compute_groups(df: pl.DataFrame, group_col: str) -> List[int]:
    if group_col not in df.columns:
        return None

    counts = df.group_by(group_col, maintain_order=True).agg(pl.len().alias("cnt"))
    return counts.get_column("cnt").to_list()
