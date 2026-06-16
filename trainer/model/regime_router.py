import gc
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.model.lgb_ranker import LGBRanker
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("regime_router", "trainhub")

from trainer.regime.regime_features import REGIME_NAMES

REGIME_FEATURE_PRIORITIES = {
    "squeeze": [
        "volatility", "reversion", "microstructure", "signals",
        "volume", "events", "momentum", "trend",
    ],
    "strong_trend": [
        "momentum", "trend", "volume", "microstructure",
        "signals", "volatility", "reversion", "events",
    ],
    "weak_trend": [
        "momentum", "volume", "signals", "microstructure",
        "trend", "volatility", "reversion", "events",
    ],
    "panic": [
        "reversion", "volatility", "volume", "microstructure",
        "signals", "events", "momentum", "trend",
    ],
    "momentum": [
        "momentum", "trend", "volume", "signals",
        "microstructure", "volatility", "reversion", "events",
    ],
    "reversal": [
        "reversion", "volatility", "signals", "microstructure",
        "volume", "events", "trend", "momentum",
    ],
    "rotational": [
        "volatility", "reversion", "microstructure", "signals",
        "volume", "trend", "momentum", "events",
    ],
    "speculative": [
        "volume", "microstructure", "momentum", "signals",
        "volatility", "trend", "reversion", "events",
    ],
}

REGIME_MODEL_PARAMS = {
    "squeeze": {
        "learning_rate": 0.02,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.6,
    },
    "strong_trend": {
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 5,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
    },
    "weak_trend": {
        "learning_rate": 0.03,
        "num_leaves": 25,
        "max_depth": 5,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
    },
    "panic": {
        "learning_rate": 0.02,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.6,
    },
    "momentum": {
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 5,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
    },
    "reversal": {
        "learning_rate": 0.02,
        "num_leaves": 20,
        "max_depth": 4,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.7,
    },
    "rotational": {
        "learning_rate": 0.02,
        "num_leaves": 20,
        "max_depth": 4,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.7,
    },
    "speculative": {
        "learning_rate": 0.03,
        "num_leaves": 25,
        "max_depth": 5,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.7,
    },
}


class RegimeRouter:

    def __init__(
        self,
        regime_col: str = "regime_trend",
        label_col: str = "label_rank_bin",
        min_samples: int = 500,
    ):
        self.regime_col = regime_col
        self.label_col = label_col
        self.min_samples = min_samples
        self.models: Dict[str, LGBRanker] = {}
        self.regime_features: Dict[str, List[str]] = {}
        self.regime_stats: Dict[str, Dict] = {}

    def train_regime_models(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        family_features: Dict[str, List[str]] = None,
        split_date=None,
    ) -> Dict[str, Dict]:
        if self.regime_col not in df.columns:
            logger.error(f"Regime column '{self.regime_col}' not found")
            return {}

        if self.label_col not in df.columns:
            logger.error(f"Label column '{self.label_col}' not found")
            return {}

        regime_values = df[self.regime_col].unique().drop_nulls().sort().to_list()
        logger.info(f"\n{'=' * 70}")
        logger.info(f"Training Regime-Specific Models ({len(regime_values)} regimes)")
        logger.info(f"{'=' * 70}")

        results = {}
        for rv in regime_values:
            name = REGIME_NAMES.get(rv, f"regime_{rv}")
            regime_df = df.filter(pl.col(self.regime_col) == rv)

            if len(regime_df) < self.min_samples:
                logger.info(f"  Skipping {name}: only {len(regime_df)} samples")
                continue

            logger.info(f"\n  [{name}] {len(regime_df):,} samples")

            regime_feat_cols = feature_cols
            if family_features is not None:
                regime_feat_cols = self._select_regime_features(
                    name, feature_cols, family_features, regime_df
                )

            if not regime_feat_cols:
                logger.info(f"  Skipping {name}: no features selected by regime IC")
                continue

            self.regime_features[name] = regime_feat_cols

            if split_date is not None:
                train_df = regime_df.filter(pl.col("date") < split_date)
                valid_df = regime_df.filter(pl.col("date") >= split_date)
                if len(valid_df) < 200:
                    train_df = regime_df
                    valid_df = None
            else:
                dates = sorted(regime_df["date"].unique().to_list())
                n = len(dates)
                split = dates[int(n * 0.8)]
                train_df = regime_df.filter(pl.col("date") < split)
                valid_df = regime_df.filter(pl.col("date") >= split)
                if len(valid_df) < 200:
                    train_df = regime_df
                    valid_df = None

            logger.info(f"    Train/Valid: {len(train_df):,} / {len(valid_df) if valid_df is not None else 0}")

            params = REGIME_MODEL_PARAMS.get(name, REGIME_MODEL_PARAMS["momentum"])
            ranker = LGBRanker(
                label_col=self.label_col,
                num_boost_round=200,
                early_stopping_rounds=30,
                **params,
            )
            ranker.fit(
                train_df,
                valid_sets=valid_df,
                feature_cols=regime_feat_cols,
                label_col=self.label_col,
            )

            self.models[name] = ranker

            top_feats = ranker.get_feature_importance(top_n=10)
            self.regime_stats[name] = {
                "samples": len(regime_df),
                "train_size": len(train_df),
                "valid_size": len(valid_df) if valid_df is not None else 0,
                "n_features": len(regime_feat_cols),
                "top_features": list(top_feats.keys())[:5],
            }

            logger.info(f"    Top features: {list(top_feats.keys())[:5]}")

            del regime_df, train_df, valid_df
            gc.collect()
            MemoryManager.log_status(f"regime model {name}")

            results[name] = self.regime_stats[name]

        self._print_regime_comparison()
        return results

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        if not self.models:
            logger.error("No regime models trained")
            return df

        if self.regime_col not in df.columns:
            logger.warning(f"Regime column '{self.regime_col}' not found, using first model")
            first_model = list(self.models.values())[0]
            return first_model.predict(df)

        all_scores = np.full(len(df), np.nan)

        for rv, name in REGIME_NAMES.items():
            if name not in self.models:
                continue

            mask = (df[self.regime_col] == rv).to_numpy()
            if mask.sum() == 0:
                continue

            regime_df = df.filter(mask)
            feat_cols = self.regime_features.get(name, None)
            if feat_cols:
                regime_df_selected = regime_df.select(["symbol", "date"] + [c for c in feat_cols if c in regime_df.columns])
            else:
                regime_df_selected = regime_df

            pred = self.models[name].predict(regime_df_selected if feat_cols else regime_df)

            if "score" in pred.columns:
                indices = np.where(mask)[0]
                all_scores[indices] = pred["score"].to_numpy()

        nan_mask = np.isnan(all_scores)
        if nan_mask.any():
            all_scores[nan_mask] = 0.0

        if "score" in df.columns:
            df = df.drop("score")
        df = df.with_columns(pl.Series("score", all_scores))

        return df

    def _select_regime_features(
        self,
        regime_name: str,
        all_features: List[str],
        family_features: Dict[str, List[str]],
        regime_df: pl.DataFrame,
    ) -> List[str]:
        priority = REGIME_FEATURE_PRIORITIES.get(regime_name, [])

        ic_target = "excess_return_5d" if "excess_return_5d" in regime_df.columns else "future_return"
        n_dates = len(regime_df["date"].unique())
        ic_threshold = 0.001 if n_dates < 100 else 0.003
        ic_results = self._fast_ic(regime_df, all_features, ic_target, min_stocks=20)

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

        if len(selected) < 20:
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
            logger.info(f"    {regime_name}: fast IC found 0 features, using top global features")
            selected = all_features[:40]

        logger.info(f"    {regime_name} features: {len(selected)} (family priority: {priority[:3]})")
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

    def _print_regime_comparison(self):
        print("\n" + "=" * 80)
        print("Regime-Specific Model Comparison")
        print("=" * 80)

        header = f"{'Regime':<15} {'Samples':>10} {'Features':>10} {'Top Features'}"
        print(header)
        print("-" * 80)

        for name, stats in self.regime_stats.items():
            top = ", ".join(stats.get("top_features", [])[:3])
            print(f"{name:<15} {stats['samples']:>10,} {stats['n_features']:>10} {top}")

        print("=" * 80)

    def save(self, subdir: str = "production"):
        for name, ranker in self.models.items():
            ranker.save_model(subdir, f"regime_router_{name}.txt")

        meta_path = PathGuard.get_model_path(subdir, "regime_router_meta.txt")
        PathGuard.ensure_dir(meta_path.parent)
        lines = []
        for name in self.models:
            lines.append(f"model:{name}")
            feat_cols = self.regime_features.get(name, [])
            lines.append(f"features:{name}:{','.join(feat_cols)}")
        meta_path.write_text("\n".join(lines))
        logger.info(f"Regime router saved: {len(self.models)} models")

    def load(self, subdir: str = "production"):
        meta_path = PathGuard.get_model_path(subdir, "regime_router_meta.txt")
        if meta_path.exists():
            lines = meta_path.read_text().strip().split("\n")
            for line in lines:
                parts = line.split(":", 2)
                if len(parts) >= 2:
                    if parts[0] == "model":
                        name = parts[1]
                        model_path = PathGuard.get_model_path(subdir, f"regime_router_{name}.txt")
                        if model_path.exists():
                            ranker = LGBRanker()
                            ranker.load_model(subdir, f"regime_router_{name}.txt")
                            self.models[name] = ranker
                    elif parts[0] == "features" and len(parts) == 3:
                        name = parts[1]
                        feats = parts[2].split(",") if parts[2] else []
                        self.regime_features[name] = feats

        logger.info(f"Regime router loaded: {len(self.models)} models")
