import gc
import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from trainer.features.feature_store import FeatureStore
from trainer.utils.memory_manager import MemoryManager

logger = Logger.get_logger("ic_engine", "trainhub")


class ICEngine:

    def calculate_ic(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        return_col: str = "future_return",
        n_sample_dates: int = 60,
    ) -> Dict[str, Dict]:
        if return_col not in df.columns:
            logger.error(f"Return column '{return_col}' not found")
            return {}

        valid_factors = [f for f in factor_list if f in df.columns]
        if not valid_factors:
            logger.warning("No valid factor columns found")
            return {}

        logger.info(f"Calculating IC for {len(valid_factors)} factors (vectorized)")

        df = self._sample_dates(df, n_sample_dates)

        df = self._add_return_rank(df, return_col)

        results = self._vectorized_ic(df, valid_factors, "return_rank")

        logger.info(f"IC calculation completed for {len(results)} factors")
        return results

    def calculate_ic_streaming(
        self,
        feature_store: FeatureStore,
        base_df: pl.DataFrame,
        factor_list: List[str],
        return_col: str = "future_return",
        n_sample_dates: int = 60,
    ) -> Dict[str, Dict]:
        if return_col not in base_df.columns:
            logger.error(f"Return column '{return_col}' not found in base_df")
            return {}

        logger.info(f"Vectorized IC for {len(factor_list)} factors (sample={n_sample_dates} dates)")

        base_df = self._sample_dates(base_df, n_sample_dates)

        return_rank_df = base_df.select(["symbol", "date", return_col]).with_columns(
            pl.col(return_col).rank(method="average").over("date").alias("return_rank")
        ).drop(return_col)

        sample_dates = set(base_df["date"].unique().to_list())

        manifest = feature_store.get_manifest()
        if manifest is None:
            logger.error("Feature store manifest not found")
            return {}

        group_features = {}
        for feat in factor_list:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) == 0:
                continue
            group_name = matches["group"][0]
            group_features.setdefault(group_name, []).append(feat)

        results = {}
        for group_name, group_feats in group_features.items():
            logger.info(f"  IC group [{group_name}]: {len(group_feats)} features")
            group_df = feature_store.load_group(group_name)
            if group_df is None:
                for feat in group_feats:
                    results[feat] = _empty_ic(feat)
                continue

            group_df = group_df.filter(pl.col("date").is_in(sample_dates))

            group_df = group_df.join(return_rank_df, on=["symbol", "date"], how="inner")

            available_feats = [f for f in group_feats if f in group_df.columns]
            if not available_feats:
                for feat in group_feats:
                    results[feat] = _empty_ic(feat)
                continue

            group_results = self._vectorized_ic(group_df, available_feats, "return_rank")
            results.update(group_results)

            del group_df
            gc.collect()
            MemoryManager.log_status(f"IC group [{group_name}] done ({len(results)}/{len(factor_list)})")

        for feat in factor_list:
            if feat not in results:
                results[feat] = _empty_ic(feat)

        logger.info(f"Vectorized IC completed: {len(results)} factors")
        return results

    def _vectorized_ic(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        return_rank_col: str = "return_rank",
    ) -> Dict[str, Dict]:
        dates = sorted(df["date"].unique().to_list())
        n_dates = len(dates)

        feature_rank_exprs = [
            pl.col(f).rank(method="average").over("date").alias(f"{f}_rank")
            for f in feature_cols
        ]
        df = df.with_columns(feature_rank_exprs)

        rank_cols = [f"{f}_rank" for f in feature_cols]

        all_ics = np.zeros((n_dates, len(feature_cols)), dtype=np.float64)
        valid_dates = 0

        for i, date in enumerate(dates):
            day_df = df.filter(pl.col("date") == date)
            n_stocks = len(day_df)
            if n_stocks < 50:
                continue

            X = day_df[rank_cols].to_numpy().astype(np.float64)
            y = day_df[return_rank_col].to_numpy().astype(np.float64)

            valid_mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
            if valid_mask.sum() < 30:
                continue
            X = X[valid_mask]
            y = y[valid_mask]

            X_dm = X - X.mean(axis=0)
            y_dm = y - y.mean()

            numerator = X_dm.T @ y_dm
            denom = np.sqrt((X_dm ** 2).sum(axis=0) * (y_dm ** 2).sum())

            ics = numerator / (denom + 1e-10)
            all_ics[valid_dates] = ics
            valid_dates += 1

        all_ics = all_ics[:valid_dates]

        results = {}
        for j, feat in enumerate(feature_cols):
            if valid_dates < 5:
                results[feat] = _empty_ic(feat)
                continue

            ic_arr = all_ics[:, j]
            ic_arr_clean = ic_arr[~np.isnan(ic_arr)]
            if len(ic_arr_clean) < 5:
                results[feat] = _empty_ic(feat)
                continue

            ic_mean = float(np.nanmean(ic_arr_clean))
            ic_std = float(np.nanstd(ic_arr_clean))
            ic_ir = ic_mean / (ic_std + 1e-10)
            n_days = len(ic_arr_clean)
            t_stat = ic_mean / (ic_std / np.sqrt(n_days) + 1e-10) if n_days > 1 else 0.0
            pos_rate = float(np.mean(ic_arr_clean > 0))
            is_significant = abs(ic_mean) >= 0.01 and abs(ic_ir) >= 0.3

            results[feat] = {
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "ic_ir": ic_ir,
                "t_stat": t_stat,
                "n_days": n_days,
                "pos_rate": pos_rate,
                "is_significant": is_significant,
            }

        return results

    def _sample_dates(self, df: pl.DataFrame, n_sample_dates: int) -> pl.DataFrame:
        if n_sample_dates <= 0:
            return df

        dates = sorted(df["date"].unique().to_list())
        n_dates = len(dates)

        if n_sample_dates >= n_dates:
            return df

        rng = np.random.RandomState(42)
        sample_idx = sorted(rng.choice(n_dates, n_sample_dates, replace=False))
        sample_dates = set(dates[i] for i in sample_idx)

        df = df.filter(pl.col("date").is_in(sample_dates))
        logger.info(f"  Sampled {n_sample_dates} dates from {n_dates} ({len(df):,} rows)")
        return df

    def _add_return_rank(self, df: pl.DataFrame, return_col: str) -> pl.DataFrame:
        return df.with_columns(
            pl.col(return_col).rank(method="average").over("date").alias("return_rank")
        )

    def calculate_ic_by_date(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        return_col: str = "future_return",
        n_sample_dates: int = 60,
    ) -> Dict[str, List[float]]:
        valid_factors = [f for f in factor_list if f in df.columns]

        df = self._sample_dates(df, n_sample_dates)
        df = self._add_return_rank(df, return_col)

        results = self._vectorized_ic(df, valid_factors, "return_rank")

        ic_by_date = {}
        for factor, stats in results.items():
            ic_by_date[factor] = [stats.get("ic_mean", 0.0)] * stats.get("n_days", 1)

        return ic_by_date

    def calculate_regime_ic(
        self,
        df: pl.DataFrame,
        factor_list: List[str],
        return_col: str = "future_return",
        regime_col: str = "regime_trend",
    ) -> Dict[str, Dict[str, Dict]]:
        if regime_col not in df.columns:
            logger.warning(f"Regime column '{regime_col}' not found")
            return {}

        regime_names = {0: "bear", 1: "sideways", 2: "bull"}
        regime_values = df[regime_col].unique().drop_nulls().sort().to_list()

        logger.info(f"Calculating regime-aware IC for {len(factor_list)} factors across {len(regime_values)} regimes")

        regime_ic = {}
        for rv in regime_values:
            name = regime_names.get(rv, f"regime_{rv}")
            regime_df = df.filter(pl.col(regime_col) == rv)
            if len(regime_df) < 100:
                logger.info(f"  Skipping regime {name}: only {len(regime_df)} samples")
                continue

            ic_results = self.calculate_ic(regime_df, factor_list, return_col, n_sample_dates=60)
            regime_ic[name] = ic_results
            logger.info(f"  Regime {name}: {len(regime_df)} samples, {sum(1 for v in ic_results.values() if v.get('is_significant', False))} significant")

        return regime_ic

    def get_regime_ic_table(
        self,
        regime_ic: Dict[str, Dict[str, Dict]],
        top_n: int = 20,
    ) -> None:
        if not regime_ic:
            return

        all_factors = set()
        for regime_results in regime_ic.values():
            all_factors.update(regime_results.keys())

        factor_global_ic = {}
        for factor in all_factors:
            ics = []
            for regime_results in regime_ic.values():
                stats = regime_results.get(factor, {})
                ic = stats.get("ic_mean", 0)
                if stats.get("n_days", 0) > 0:
                    ics.append(abs(ic))
            factor_global_ic[factor] = np.mean(ics) if ics else 0

        sorted_factors = sorted(factor_global_ic.items(), key=lambda x: x[1], reverse=True)[:top_n]

        regime_names = list(regime_ic.keys())
        header = f"{'Feature':<35}"
        for rn in regime_names:
            header += f" {rn:>10}"
        header += f" {'Global':>10}"

        print("\n" + "=" * (35 + 12 * (len(regime_names) + 1)))
        print("Regime-Aware IC Table")
        print("=" * (35 + 12 * (len(regime_names) + 1)))
        print(header)
        print("-" * (35 + 12 * (len(regime_names) + 1)))

        for factor, _ in sorted_factors:
            row = f"{factor:<35}"
            for rn in regime_names:
                stats = regime_ic[rn].get(factor, {})
                ic = stats.get("ic_mean", 0)
                row += f" {ic:>10.4f}"
            row += f" {factor_global_ic[factor]:>10.4f}"
            print(row)

        print("=" * (35 + 12 * (len(regime_names) + 1)))

    def select_significant(
        self,
        ic_results: Dict[str, Dict],
        min_ic: float = 0.01,
        min_ir: float = 0.3,
    ) -> List[str]:
        significant = [
            factor
            for factor, result in ic_results.items()
            if abs(result.get("ic_mean", 0)) >= min_ic
            and abs(result.get("ic_ir", 0)) >= min_ir
            and result.get("is_significant", False)
        ]
        logger.info(f"Selected {len(significant)} significant factors out of {len(ic_results)}")
        return significant

    def to_dataframe(self, ic_results: Dict[str, Dict]) -> pl.DataFrame:
        if not ic_results:
            return pl.DataFrame()

        rows = []
        for alpha, stats in ic_results.items():
            rows.append({
                "alpha": alpha,
                "ic_mean": stats.get("ic_mean", 0.0),
                "ic_std": stats.get("ic_std", 0.0),
                "ic_ir": stats.get("ic_ir", 0.0),
                "t_stat": stats.get("t_stat", 0.0),
                "n_days": stats.get("n_days", 0),
                "pos_rate": stats.get("pos_rate", 0.0),
                "is_significant": stats.get("is_significant", False),
            })

        return pl.DataFrame(rows)

    def get_ic_weighted_combination(
        self,
        ic_results: Dict[str, Dict],
        method: str = "ir_weighted",
    ) -> Dict[str, float]:
        valid = {
            k: v for k, v in ic_results.items()
            if v.get("is_significant", False) and not np.isnan(v.get("ic_mean", np.nan))
        }

        if not valid:
            return {}

        if method == "ir_weighted":
            weights = {k: v["ic_mean"] * v["ic_ir"] for k, v in valid.items()}
        elif method == "ic_weighted":
            weights = {k: abs(v["ic_mean"]) for k, v in valid.items()}
        elif method == "equal_weighted":
            n = len(valid)
            weights = {k: 1.0 / n for k in valid}
        else:
            weights = {k: v["ic_mean"] * v["ic_ir"] for k, v in valid.items()}

        total = sum(abs(w) for w in weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        return weights


def _empty_ic(factor: str) -> Dict:
    return {
        "ic_mean": 0.0,
        "ic_std": 0.0,
        "ic_ir": 0.0,
        "t_stat": 0.0,
        "n_days": 0,
        "pos_rate": 0.0,
        "is_significant": False,
    }
