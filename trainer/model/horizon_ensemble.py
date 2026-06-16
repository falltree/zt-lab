import gc
import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.model.lgb_ranker import LGBRanker
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("horizon_ensemble", "trainhub")

HORIZON_CONFIG = {
    "1d": {
        "label_col": "rank_bin_1d",
        "excess_col": "excess_return_1d",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 3,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.5,
        "num_boost_round": 150,
        "weight": 0.15,
    },
    "5d": {
        "label_col": "rank_bin_5d",
        "excess_col": "excess_return_5d",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 5,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.7,
        "num_boost_round": 200,
        "weight": 0.50,
    },
    "10d": {
        "label_col": "rank_bin_10d",
        "excess_col": "excess_return_10d",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 5,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.7,
        "num_boost_round": 200,
        "weight": 0.25,
    },
    "20d": {
        "label_col": "rank_bin_20d",
        "excess_col": "excess_return_20d",
        "learning_rate": 0.02,
        "num_leaves": 63,
        "max_depth": 6,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "num_boost_round": 250,
        "weight": 0.10,
    },
}

HORIZON_FAMILY_PRIORITY = {
    "1d": ["microstructure", "signals", "freshness", "volume", "events"],
    "5d": ["volume", "momentum", "volatility", "microstructure", "signals"],
    "10d": ["momentum", "trend", "volume", "volatility", "reversion"],
    "20d": ["trend", "momentum", "reversion", "volatility", "volume"],
}


class HorizonEnsemble:

    def __init__(self, horizons: List[str] = None):
        self.horizons = horizons or ["5d", "10d"]
        self.models: Dict[str, LGBRanker] = {}
        self.weights: Dict[str, float] = {}
        self.horizon_features: Dict[str, List[str]] = {}
        self.horizon_stats: Dict[str, Dict] = {}

    def train(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        family_features: Dict[str, List[str]] = None,
        split_date=None,
    ) -> Dict[str, Dict]:
        logger.info(f"\n{'=' * 70}")
        logger.info(f"Training Multi-Horizon Ensemble ({len(self.horizons)} horizons)")
        logger.info(f"{'=' * 70}")

        results = {}
        for horizon in self.horizons:
            cfg = HORIZON_CONFIG.get(horizon)
            if cfg is None:
                logger.warning(f"Unknown horizon: {horizon}")
                continue

            label_col = cfg["label_col"]
            if label_col not in df.columns:
                logger.warning(f"Label {label_col} not found, skipping horizon {horizon}")
                continue

            logger.info(f"\n  [{horizon}] label={label_col}")

            horizon_df = df.filter(pl.col(label_col).is_not_null())
            if len(horizon_df) < 500:
                logger.warning(f"  Only {len(horizon_df)} samples for {horizon}, skipping")
                continue

            horizon_feat = feature_cols
            if family_features is not None:
                horizon_feat = self._select_horizon_features(
                    horizon, feature_cols, family_features, horizon_df, cfg
                )

            if not horizon_feat:
                logger.info(f"  Skipping {horizon}: no features selected by horizon IC")
                continue

            self.horizon_features[horizon] = horizon_feat

            if split_date is not None:
                train_df = horizon_df.filter(pl.col("date") < split_date)
                valid_df = horizon_df.filter(pl.col("date") >= split_date)
                if len(valid_df) < 200:
                    train_df = horizon_df
                    valid_df = None
            else:
                dates = sorted(horizon_df["date"].unique().to_list())
                n = len(dates)
                split = dates[int(n * 0.8)]
                train_df = horizon_df.filter(pl.col("date") < split)
                valid_df = horizon_df.filter(pl.col("date") >= split)
                if len(valid_df) < 200:
                    train_df = horizon_df
                    valid_df = None

            logger.info(f"    Train/Valid: {len(train_df):,} / {len(valid_df) if valid_df is not None else 0}")

            ranker = LGBRanker(
                label_col=label_col,
                learning_rate=cfg["learning_rate"],
                num_leaves=cfg["num_leaves"],
                max_depth=cfg["max_depth"],
                min_data_in_leaf=cfg["min_data_in_leaf"],
                feature_fraction=cfg["feature_fraction"],
                num_boost_round=cfg["num_boost_round"],
                early_stopping_rounds=30,
            )
            ranker.fit(
                train_df,
                valid_sets=valid_df,
                feature_cols=horizon_feat,
                label_col=label_col,
            )

            self.models[horizon] = ranker
            self.weights[horizon] = cfg["weight"]

            top_feats = ranker.get_feature_importance(top_n=5)
            self.horizon_stats[horizon] = {
                "label": label_col,
                "samples": len(horizon_df),
                "n_features": len(horizon_feat),
                "top_features": list(top_feats.keys())[:3],
            }

            logger.info(f"    Top features: {list(top_feats.keys())[:3]}")

            del horizon_df, train_df, valid_df
            gc.collect()
            MemoryManager.log_status(f"horizon {horizon}")

            results[horizon] = self.horizon_stats[horizon]

        self._normalize_weights()
        self._print_comparison()
        return results

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        if not self.models:
            logger.error("No horizon models trained")
            return df

        predictions = {}
        for horizon, ranker in self.models.items():
            feat_cols = self.horizon_features.get(horizon)
            if feat_cols:
                available = [c for c in feat_cols if c in df.columns]
                pred_df = ranker.predict(df.select(["symbol", "date"] + available))
            else:
                pred_df = ranker.predict(df)

            if "score" in pred_df.columns:
                predictions[horizon] = pred_df["score"].to_numpy()

        if not predictions:
            return df

        weighted = np.zeros(len(df))
        for horizon, scores in predictions.items():
            w = self.weights.get(horizon, 0)
            weighted += w * scores

        if "score" in df.columns:
            df = df.drop("score")
        df = df.with_columns(pl.Series("score", weighted))

        return df

    def _select_horizon_features(
        self,
        horizon: str,
        all_features: List[str],
        family_features: Dict[str, List[str]],
        df: pl.DataFrame,
        cfg: Dict,
    ) -> List[str]:
        priority = HORIZON_FAMILY_PRIORITY.get(horizon, [])

        excess_col = cfg.get("excess_col", "excess_return_5d")
        if excess_col not in df.columns:
            excess_col = "future_return"

        n_dates = len(df["date"].unique())
        ic_threshold = 0.001 if n_dates < 100 else 0.003
        ic_results = self._fast_ic(df, all_features, excess_col, min_stocks=20)

        selected = []
        for family in priority:
            family_feats = family_features.get(family, [])
            scored = []
            for feat in family_feats:
                stats = ic_results.get(feat, {})
                ic = abs(stats.get("ic_mean", 0))
                ir = abs(stats.get("ic_ir", 0))
                if stats.get("n_days", 0) > 0 and ic > ic_threshold:
                    scored.append((feat, ic * ir))
            scored.sort(key=lambda x: x[1], reverse=True)
            selected.extend([f for f, _ in scored[:8]])

        if len(selected) < 30:
            remaining = [f for f in all_features if f not in selected]
            scored = []
            for feat in remaining:
                stats = ic_results.get(feat, {})
                ic = abs(stats.get("ic_mean", 0))
                ir = abs(stats.get("ic_ir", 0))
                if stats.get("n_days", 0) > 0 and ic > ic_threshold:
                    scored.append((feat, ic * ir))
            scored.sort(key=lambda x: x[1], reverse=True)
            selected.extend([f for f, _ in scored[:max(30 - len(selected), 10)]])

        if not selected:
            logger.info(f"    {horizon}: fast IC found 0 features, using top global features")
            selected = all_features[:40]

        logger.info(f"    {horizon} features: {len(selected)} (priority: {priority[:3]})")
        return selected

    @staticmethod
    def _fast_ic(
        df: pl.DataFrame,
        factor_list: List[str],
        return_col: str,
        n_sample_dates: int = 60,
        min_stocks: int = 50,
    ) -> Dict[str, Dict]:
        valid_factors = [f for f in factor_list if f in df.columns]
        if not valid_factors or return_col not in df.columns:
            return {}

        dates = sorted(df["date"].unique().to_list())
        if len(dates) > n_sample_dates:
            step = max(1, len(dates) // n_sample_dates)
            sample_dates = set(dates[i] for i in range(0, len(dates), step))
        else:
            sample_dates = set(dates)

        sampled = df.filter(pl.col("date").is_in(sample_dates))
        ret_vals = sampled[return_col].to_numpy()
        date_col = sampled["date"].to_numpy()

        unique_dates = sorted(sample_dates)
        date_idx = {d: i for i, d in enumerate(unique_dates)}
        date_indices = np.array([date_idx.get(d, -1) for d in date_col], dtype=np.int32)

        ret_ranked = np.zeros_like(ret_vals, dtype=np.float64)
        for i in range(len(unique_dates)):
            mask = date_indices == i
            if mask.sum() < min_stocks:
                continue
            ret_ranked[mask] = np.argsort(np.argsort(ret_vals[mask]))

        results = {}
        for f in valid_factors:
            f_vals = sampled[f].to_numpy()
            ic_series = []
            for i in range(len(unique_dates)):
                mask = date_indices == i
                if mask.sum() < min_stocks:
                    continue
                f_day = f_vals[mask]
                r_day = ret_ranked[mask]
                valid_mask = np.isfinite(f_day) & np.isfinite(r_day)
                if valid_mask.sum() < min_stocks // 2:
                    continue
                f_rank = np.argsort(np.argsort(f_day[valid_mask])).astype(np.float64)
                r_rank = r_day[valid_mask]
                corr = np.corrcoef(f_rank, r_rank)[0, 1]
                ic_series.append(corr)

            if len(ic_series) < 5:
                results[f] = {"ic_mean": 0, "ic_ir": 0, "n_days": 0}
                continue

            ic_arr = np.array(ic_series, dtype=np.float64)
            ic_arr_clean = ic_arr[~np.isnan(ic_arr)]
            if len(ic_arr_clean) < 5:
                results[f] = {"ic_mean": 0, "ic_ir": 0, "n_days": 0}
                continue

            ic_mean = float(np.nanmean(ic_arr_clean))
            ic_std = float(np.nanstd(ic_arr_clean))
            ic_ir = ic_mean / (ic_std + 1e-10)
            results[f] = {"ic_mean": ic_mean, "ic_ir": ic_ir, "n_days": len(ic_arr_clean)}

        return results

    def _normalize_weights(self):
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}

    def _print_comparison(self):
        print("\n" + "=" * 80)
        print("Multi-Horizon Ensemble Comparison")
        print("=" * 80)

        header = f"{'Horizon':<10} {'Weight':>8} {'Features':>10} {'Label':<20} {'Top Features'}"
        print(header)
        print("-" * 80)

        for horizon in self.horizons:
            if horizon not in self.models:
                continue
            stats = self.horizon_stats.get(horizon, {})
            top = ", ".join(stats.get("top_features", [])[:3])
            print(f"{horizon:<10} {self.weights[horizon]:>7.0%} {stats.get('n_features', 0):>10} {stats.get('label', ''):<20} {top}")

        print("=" * 80)

    def save(self, subdir: str = "production"):
        for horizon, ranker in self.models.items():
            ranker.save_model(subdir, f"horizon_{horizon}.txt")

        meta_path = PathGuard.get_model_path(subdir, "horizon_ensemble_meta.txt")
        PathGuard.ensure_dir(meta_path.parent)
        lines = []
        for horizon in self.models:
            lines.append(f"model:{horizon}:{self.weights.get(horizon, 0)}")
            feat_cols = self.horizon_features.get(horizon, [])
            lines.append(f"features:{horizon}:{','.join(feat_cols)}")
        meta_path.write_text("\n".join(lines))
        logger.info(f"Horizon ensemble saved: {len(self.models)} models")

    def load(self, subdir: str = "production"):
        meta_path = PathGuard.get_model_path(subdir, "horizon_ensemble_meta.txt")
        if meta_path.exists():
            lines = meta_path.read_text().strip().split("\n")
            for line in lines:
                parts = line.split(":", 2)
                if len(parts) >= 2:
                    if parts[0] == "model" and len(parts) == 3:
                        horizon = parts[1]
                        self.weights[horizon] = float(parts[2])
                        model_path = PathGuard.get_model_path(subdir, f"horizon_{horizon}.txt")
                        if model_path.exists():
                            ranker = LGBRanker()
                            ranker.load_model(subdir, f"horizon_{horizon}.txt")
                            self.models[horizon] = ranker
                    elif parts[0] == "features" and len(parts) == 3:
                        horizon = parts[1]
                        feats = parts[2].split(",") if parts[2] else []
                        self.horizon_features[horizon] = feats

        logger.info(f"Horizon ensemble loaded: {len(self.models)} models")
