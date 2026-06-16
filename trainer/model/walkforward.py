import gc
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.logger import Logger
from trainer.model.lgb_ranker import LGBRanker
from trainer.research.research_cache import ResearchCache

logger = Logger.get_logger("walkforward", "trainhub")

from trainer.regime.regime_features import REGIME_NAMES


class WalkForward:

    def __init__(
        self,
        train_months: int = 18,
        test_months: int = 3,
        step_months: int = 1,
        min_train_days: int = 120,
        regime_col: str = "regime_trend",
        label_col: str = "label_rank_bin",
        return_col: str = "excess_return_5d",
        time_decay_halflife: int = 90,
        time_decay_floor: float = 0.2,
    ):
        self.train_months = train_months
        self.test_months = test_months
        self.step_months = step_months
        self.min_train_days = min_train_days
        self.regime_col = regime_col
        self.label_col = label_col
        self.return_col = return_col
        self.time_decay_halflife = time_decay_halflife
        self.time_decay_floor = time_decay_floor

    def run(
        self,
        df: pl.DataFrame,
        feature_cols: List[str] = None,
        model_params: Dict = None,
    ) -> Dict[int, Dict]:
        if feature_cols is None:
            feature_cols = self._auto_detect_features(df)

        df = df.sort("date")

        actual_return_col = self.return_col
        if actual_return_col not in df.columns:
            actual_return_col = "future_return"
        if actual_return_col not in df.columns:
            logger.error(f"No return column found")
            return {}

        if self.label_col not in df.columns:
            logger.error(f"Label column '{self.label_col}' not found")
            return {}

        df = df.with_columns(
            pl.col("date").cast(pl.Utf8).str.slice(0, 7).alias("ym")
        )

        unique_ym = sorted(df["ym"].unique().to_list())
        n_ym = len(unique_ym)

        if n_ym < self.train_months + self.test_months:
            logger.warning(f"Not enough months ({n_ym}) for walkforward")
            return {}

        results = {}
        fold_id = 0

        start_idx = 0
        while True:
            train_end_idx = start_idx + self.train_months
            test_end_idx = train_end_idx + self.test_months

            if train_end_idx >= n_ym:
                break

            train_ym_set = set(unique_ym[start_idx:train_end_idx])
            actual_test_ym = unique_ym[train_end_idx:min(test_end_idx, n_ym)]
            if not actual_test_ym:
                break
            test_ym_set = set(actual_test_ym)

            # Filter only this fold's data (not the entire dataset)
            fold_ym_set = train_ym_set | test_ym_set
            fold_df = df.filter(pl.col("ym").is_in(fold_ym_set))
            train_df = fold_df.filter(pl.col("ym").is_in(train_ym_set))
            test_df = fold_df.filter(pl.col("ym").is_in(test_ym_set))
            del fold_df

            if len(train_df) < 500 or len(test_df) < 100:
                start_idx += self.step_months
                del train_df, test_df
                continue

            valid_factors = [f for f in feature_cols if f in df.columns]
            if not valid_factors:
                start_idx += self.step_months
                del train_df, test_df
                continue

            train_dates = sorted(train_df["date"].unique().to_list())
            test_dates = sorted(test_df["date"].unique().to_list())
            if len(train_dates) < self.min_train_days:
                start_idx += self.step_months
                del train_df, test_df
                continue

            fold_result = self._evaluate_fold(
                train_df, test_df, valid_factors, actual_return_col, model_params
            )

            fold_result["train_dates"] = [str(d) for d in train_dates[:3]] + ["..."] + [str(d) for d in train_dates[-3:]]
            fold_result["test_dates"] = [str(d) for d in test_dates]
            fold_result["train_n"] = len(train_df)
            fold_result["test_n"] = len(test_df)

            train_regime_dist = self._regime_distribution(train_df)
            test_regime_dist = self._regime_distribution(test_df)
            fold_result["train_regime"] = train_regime_dist
            fold_result["test_regime"] = test_regime_dist

            results[fold_id] = fold_result

            test_ic = fold_result.get("test_ic", 0)
            test_ir = fold_result.get("test_ir", 0)
            regime_str = " ".join(f"{k}={v:.0%}" for k, v in test_regime_dist.items())
            logger.info(
                f"Fold {fold_id}: test_ic={test_ic:.4f} ir={test_ir:.4f} "
                f"regime=[{regime_str}]"
            )

            fold_id += 1
            start_idx += self.step_months

            # Release fold memory immediately
            del train_df, test_df, fold_result
            gc.collect()

        if results:
            self._print_summary(results)

        return results

    def _evaluate_fold(
        self,
        train_df: pl.DataFrame,
        test_df: pl.DataFrame,
        feature_cols: List[str],
        return_col: str,
        model_params: Dict = None,
    ) -> Dict:
        train_df = self._add_time_decay_weights(train_df)

        params = model_params or {}
        ranker = LGBRanker(
            label_col=self.label_col,
            num_boost_round=params.get("num_boost_round", 200),
            learning_rate=params.get("learning_rate", 0.03),
            num_leaves=params.get("num_leaves", 31),
            max_depth=params.get("max_depth", 5),
            min_data_in_leaf=params.get("min_data_in_leaf", 100),
            feature_fraction=params.get("feature_fraction", 0.6),
            bagging_fraction=params.get("bagging_fraction", 0.7),
            early_stopping_rounds=params.get("early_stopping_rounds", 30),
        )

        try:
            all_dates = train_df["date"].unique().sort()
            split_idx = int(len(all_dates) * 0.85)
            split_date = all_dates[split_idx]
            wf_train = train_df.filter(pl.col("date") < split_date)
            wf_valid = train_df.filter(pl.col("date") >= split_date)
            if len(wf_valid) < 200:
                wf_valid = None

            ranker.fit(
                wf_train,
                valid_sets=wf_valid,
                feature_cols=feature_cols,
                label_col=self.label_col,
            )

            pred_train = ranker.predict(train_df)
            pred_test = ranker.predict(test_df)

            train_ic, train_ir = self._compute_daily_ic(pred_train, return_col)
            test_ic, test_ir = self._compute_daily_ic(pred_test, return_col)

            test_regime_ic = self._compute_regime_ic(pred_test, return_col)

            top_features = ranker.get_feature_importance(top_n=10)
            best_iter = ranker.model.best_iteration if hasattr(ranker.model, 'best_iteration') else -1

        except Exception as e:
            logger.warning(f"Model training failed in fold: {e}")
            train_ic, train_ir = 0.0, 0.0
            test_ic, test_ir = 0.0, 0.0
            test_regime_ic = {}
            top_features = {}
            best_iter = -1

        return {
            "train_ic": train_ic,
            "train_ir": train_ir,
            "test_ic": test_ic,
            "test_ir": test_ir,
            "test_regime_ic": test_regime_ic,
            "best_iteration": best_iter,
            "top_features": list(top_features.keys())[:5],
        }

    def _add_time_decay_weights(self, df: pl.DataFrame) -> pl.DataFrame:
        if "date" not in df.columns:
            return df

        max_date = df["date"].max()
        decay_factor = np.log(2) / self.time_decay_halflife

        df = df.with_columns(
            (max_date - pl.col("date")).dt.total_days().alias("_days_ago")
        )
        days_ago = df["_days_ago"].to_numpy().astype(np.float64)
        weights = np.where(
            days_ago > 0,
            np.exp(-decay_factor * days_ago),
            1.0,
        )

        min_weight = float(np.min(weights))
        if min_weight < self.time_decay_floor:
            scale = self.time_decay_floor / (min_weight + 1e-10)
            weights = np.clip(weights * scale, 0.0, 1.0)

        df = df.with_columns(pl.Series("sample_weight", weights))
        df = df.drop("_days_ago")
        return df

    def _compute_daily_ic(
        self,
        df: pl.DataFrame,
        return_col: str,
    ) -> Tuple[float, float]:
        if "score" not in df.columns or return_col not in df.columns:
            return 0.0, 0.0
        return ResearchCache.vectorized_score_ic(df, "score", return_col)

    def _compute_regime_ic(
        self,
        df: pl.DataFrame,
        return_col: str,
    ) -> Dict[str, Dict]:
        if self.regime_col not in df.columns:
            return {}
        return ResearchCache.vectorized_regime_score_ic(df, self.regime_col, "score", return_col)

    def _regime_distribution(self, df: pl.DataFrame) -> Dict[str, float]:
        if self.regime_col not in df.columns:
            return {}

        total = len(df)
        dist = {}
        regime_vals = df[self.regime_col].drop_nulls().unique().to_list()
        for rv in sorted(regime_vals):
            n = len(df.filter(pl.col(self.regime_col) == rv))
            if n > 0:
                name = REGIME_NAMES.get(rv, f"regime_{rv}")
                dist[name] = n / total

        return dist

    def _print_summary(self, results: Dict[int, Dict]):
        print("\n" + "=" * 90)
        print("Rolling WalkForward Summary")
        print("=" * 90)

        test_ics = []
        test_irs = []
        regime_ic_agg = {}

        header = f"{'Fold':<6} {'TestIC':>8} {'TestIR':>8} {'BestIter':>9} {'Regime Distribution'}"
        print(header)
        print("-" * 90)

        for fold_id, r in results.items():
            test_ic = r.get("test_ic", 0)
            test_ir = r.get("test_ir", 0)
            best_iter = r.get("best_iteration", -1)
            test_ics.append(test_ic)
            test_irs.append(test_ir)

            regime_dist = r.get("test_regime", {})
            regime_str = " ".join(f"{k}={v:.0%}" for k, v in regime_dist.items())

            print(f"{fold_id:<6} {test_ic:>8.4f} {test_ir:>8.4f} {best_iter:>9} {regime_str}")

            for regime_name, regime_data in r.get("test_regime_ic", {}).items():
                if regime_name not in regime_ic_agg:
                    regime_ic_agg[regime_name] = []
                regime_ic_agg[regime_name].append(regime_data.get("ic_mean", 0))

        print("-" * 90)

        if test_ics:
            ic_arr = np.array(test_ics)
            ir_arr = np.array(test_irs)
            print(f"\n  Overall: IC mean={np.mean(ic_arr):.4f} std={np.std(ic_arr):.4f} "
                  f"IR={np.mean(ic_arr)/(np.std(ic_arr)+1e-10):.4f} "
                  f"pos_rate={np.mean(ic_arr > 0):.0%} folds={len(ic_arr)}")
            print(f"  IR mean={np.mean(ir_arr):.4f}")

        if regime_ic_agg:
            print(f"\n  Regime-Specific IC (across folds):")
            for regime_name, ics in regime_ic_agg.items():
                r_arr = np.array(ics)
                print(f"    {regime_name:<12} IC={np.mean(r_arr):>8.4f} "
                      f"std={np.std(r_arr):>8.4f} "
                      f"pos_rate={np.mean(r_arr > 0):.0%} "
                      f"folds={len(r_arr)}")

        stable_folds = sum(1 for ic in test_ics if abs(ic) > 0.01)
        print(f"\n  Stable folds (|IC|>0.01): {stable_folds}/{len(test_ics)}")

        print("=" * 90)

    @staticmethod
    def _auto_detect_features(df: pl.DataFrame) -> List[str]:
        from trainer.loader import REGISTERED_FACTORS
        registered = set(REGISTERED_FACTORS)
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
            "sample_weight",
        }
        prefixes = ("m60_", "ev_", "cs_", "decay_", "inter_", "sig_", "fresh_", "combo_")
        cols = []
        for c in df.columns:
            if c in exclude:
                continue
            if c in registered or c.startswith(prefixes):
                cols.append(c)
        return cols
