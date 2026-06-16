import gc
import numpy as np
import polars as pl
from typing import List, Dict, Optional
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("regime_features", "trainhub")

REGIME_NAMES = {
    0: "squeeze",
    1: "strong_trend",
    2: "weak_trend",
    3: "panic",
    4: "momentum",
    5: "reversal",
}

REGIME_VOL_NAMES = {
    0: "low_vol",
    1: "high_vol",
}

REGIME_LIQUIDITY_NAMES = {
    0: "panic",
    1: "normal",
    2: "euphoric",
}


class RegimeFeatures:

    def __init__(self, n_regimes: int = 6, random_state: int = 42):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self._gmm: Optional[GaussianMixture] = None
        self._scaler: Optional[StandardScaler] = None
        self._feature_names: List[str] = []
        self._market_index: Optional[pl.DataFrame] = None

    def build(self, df: pl.DataFrame) -> pl.DataFrame:
        if "date" not in df.columns:
            logger.error("DataFrame must contain 'date' column")
            return df

        df = df.sort(["symbol", "date"])
        df = self._add_market_features(df)
        df = self._add_regime_labels(df)
        df = self._add_stock_regime_features(df)

        regime_cols = [c for c in df.columns if c.startswith("regime_") or c.startswith("mkt_")]
        logger.info(f"Generated {len(regime_cols)} regime features")
        return df

    def _add_market_features(self, df: pl.DataFrame) -> pl.DataFrame:
        if "close" not in df.columns:
            logger.warning("No 'close' column, skipping market features")
            return df

        daily_agg = df.group_by("date").agg([
            pl.col("close").pct_change().median().alias("_mkt_ret"),
            pl.col("close").pct_change().std().alias("_mkt_vol"),
            pl.col("close").count().alias("_mkt_breadth"),
            (pl.col("close").pct_change() > 0).sum().alias("_mkt_advancing"),
        ])

        if "vol" in df.columns:
            daily_agg_vol = df.group_by("date").agg([
                pl.col("vol").median().alias("_mkt_turnover"),
                pl.col("vol").sum().alias("_mkt_total_volume"),
            ])
            daily_agg = daily_agg.join(daily_agg_vol, on="date", how="left")
        else:
            daily_agg = daily_agg.with_columns([
                pl.lit(0.0).alias("_mkt_turnover"),
                pl.lit(0.0).alias("_mkt_total_volume"),
            ])

        if "adx" in df.columns:
            daily_agg_adx = df.group_by("date").agg([
                (pl.col("adx") > 25).cast(pl.Int32).mean().alias("_mkt_trend_pct"),
                pl.col("adx").median().alias("_mkt_adx_avg"),
            ])
            daily_agg = daily_agg.join(daily_agg_adx, on="date", how="left")
        else:
            daily_agg = daily_agg.with_columns([
                pl.lit(0.0).alias("_mkt_trend_pct"),
                pl.lit(0.0).alias("_mkt_adx_avg"),
            ])

        if "band_width" in df.columns:
            daily_agg_bw = df.group_by("date").agg([
                pl.col("band_width").median().alias("_mkt_bw_avg"),
                pl.col("band_width").std().alias("_mkt_dispersion"),
            ])
            daily_agg = daily_agg.join(daily_agg_bw, on="date", how="left")
        else:
            daily_agg = daily_agg.with_columns([
                pl.lit(0.0).alias("_mkt_bw_avg"),
                pl.lit(0.0).alias("_mkt_dispersion"),
            ])

        daily_agg = daily_agg.sort("date")

        daily_agg = daily_agg.with_columns([
            (pl.col("_mkt_advancing") / (pl.col("_mkt_breadth") + 1)).alias("_mkt_breadth_ratio_raw"),
        ])

        mkt_ret = daily_agg["_mkt_ret"].fill_null(0).to_numpy()
        cum_ret = np.cumprod(1.0 + mkt_ret)
        daily_agg = daily_agg.with_columns(
            pl.Series("_mkt_proxy_index", cum_ret)
        )

        daily_agg = daily_agg.with_columns([
            pl.col("_mkt_proxy_index").rolling_mean(5).alias("mkt_ma_short"),
            pl.col("_mkt_proxy_index").rolling_mean(20).alias("mkt_ma_mid"),
            pl.col("_mkt_proxy_index").rolling_mean(60).alias("mkt_ma_long"),
            pl.col("_mkt_ret").rolling_mean(5).alias("mkt_ret_sma5"),
            pl.col("_mkt_ret").rolling_mean(20).alias("mkt_ret_sma20"),
            pl.col("_mkt_vol").rolling_mean(5).alias("mkt_vol_sma5"),
            pl.col("_mkt_vol").rolling_mean(20).alias("mkt_vol_sma20"),
            pl.col("_mkt_breadth").rolling_mean(20).alias("mkt_breadth_sma20"),
            pl.col("_mkt_breadth_ratio_raw").rolling_mean(20).alias("mkt_breadth_ratio"),
            pl.col("_mkt_turnover").rolling_mean(20).alias("mkt_turnover_sma20"),
            pl.col("_mkt_trend_pct").rolling_mean(20).alias("mkt_trend_pct_sma20"),
            pl.col("_mkt_adx_avg").rolling_mean(20).alias("mkt_adx_sma20"),
            pl.col("_mkt_bw_avg").rolling_mean(20).alias("mkt_bw_sma20"),
            pl.col("_mkt_dispersion").rolling_mean(20).alias("mkt_dispersion_sma20"),
            pl.col("_mkt_ret").rolling_std(20).alias("mkt_realized_vol"),
            pl.col("_mkt_total_volume").rolling_mean(20).alias("mkt_liquidity_sma"),
        ])

        drop_raw = [c for c in daily_agg.columns if c.startswith("_")]
        daily_agg = daily_agg.drop(drop_raw)

        self._market_index = daily_agg.select([
            "date", "mkt_ma_short", "mkt_ma_mid", "mkt_ma_long",
            "mkt_realized_vol", "mkt_ret_sma20", "mkt_liquidity_sma",
        ])

        df = df.join(daily_agg, on="date", how="left")
        return df

    def _add_regime_labels(self, df: pl.DataFrame) -> pl.DataFrame:
        mkt_cols = [c for c in ["mkt_ret_sma20", "mkt_vol_sma20"] if c in df.columns]
        if len(mkt_cols) < 2:
            logger.warning("Market features not available, assigning default regime")
            df = df.with_columns([
                pl.lit(0).cast(pl.Int8).alias("regime_trend"),
                pl.lit(0).cast(pl.Int8).alias("regime_vol"),
                pl.lit(1).cast(pl.Int8).alias("regime_liquidity"),
            ])
            return df

        regime_daily = df.group_by("date").agg([
            pl.col("mkt_ret_sma20").first().alias("mkt_ret_sma20"),
            pl.col("mkt_vol_sma20").first().alias("mkt_vol_sma20"),
            pl.col("mkt_breadth_ratio").first().alias("mkt_breadth_ratio"),
            pl.col("mkt_turnover_sma20").first().alias("mkt_turnover_sma20"),
            pl.col("mkt_trend_pct_sma20").first().alias("mkt_trend_pct_sma20"),
            pl.col("mkt_realized_vol").first().alias("mkt_realized_vol"),
            pl.col("mkt_adx_sma20").first().alias("mkt_adx_sma20"),
            pl.col("mkt_dispersion_sma20").first().alias("mkt_dispersion_sma20"),
        ]).sort("date").drop_nulls()

        if len(regime_daily) < 60:
            logger.warning(f"Too few valid dates for GMM ({len(regime_daily)}), using fallback")
            df = self._fallback_regime(df)
            return df

        gmm_features = [
            "mkt_ret_sma20",
            "mkt_vol_sma20",
            "mkt_breadth_ratio",
            "mkt_turnover_sma20",
            "mkt_trend_pct_sma20",
            "mkt_realized_vol",
            "mkt_adx_sma20",
            "mkt_dispersion_sma20",
        ]

        available_features = [f for f in gmm_features if f in regime_daily.columns]
        if len(available_features) < 3:
            logger.warning("Too few market features for GMM, using fallback")
            df = self._fallback_regime(df)
            return df

        self._feature_names = available_features
        X = regime_daily.select(available_features).fill_null(0).to_numpy()

        nan_mask = ~np.isfinite(X)
        if nan_mask.any():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self._scaler = scaler

        n_regimes = min(self.n_regimes, len(regime_daily) // 30)
        n_regimes = max(n_regimes, 3)

        gmm = GaussianMixture(
            n_components=n_regimes,
            covariance_type="full",
            random_state=self.random_state,
            n_init=5,
            max_iter=200,
        )
        labels = gmm.fit_predict(X_scaled)
        self._gmm = gmm

        regime_daily = regime_daily.with_columns(
            pl.Series("regime_trend", labels).cast(pl.Int8)
        )

        self._log_regime_distribution(regime_daily, available_features)

        regime_map = regime_daily.select(["date", "regime_trend"])
        if "regime_trend" in df.columns:
            df = df.drop("regime_trend")
        df = df.join(regime_map, on="date", how="left")

        if "mkt_vol_sma20" in df.columns:
            vol_median = df.select(pl.col("mkt_vol_sma20").median()).item()
            df = df.with_columns(
                pl.when(pl.col("mkt_vol_sma20") > vol_median)
                .then(pl.lit(1))
                .otherwise(pl.lit(0))
                .alias("regime_vol")
                .cast(pl.Int8)
            )
        else:
            df = df.with_columns(pl.lit(0).cast(pl.Int8).alias("regime_vol"))

        df = self._classify_liquidity_regime(df)

        return df

    def _fallback_regime(self, df: pl.DataFrame) -> pl.DataFrame:
        if "mkt_ret_sma20" not in df.columns:
            df = df.with_columns([
                pl.lit(0).cast(pl.Int8).alias("regime_trend"),
                pl.lit(0).cast(pl.Int8).alias("regime_vol"),
                pl.lit(1).cast(pl.Int8).alias("regime_liquidity"),
            ])
            return df

        regime_daily = df.group_by("date").agg([
            pl.col("mkt_ret_sma20").first().alias("mkt_ret_sma20"),
            pl.col("mkt_vol_sma20").first().alias("mkt_vol_sma20"),
        ]).sort("date").drop_nulls()

        if len(regime_daily) < 60:
            df = df.with_columns([
                pl.lit(0).cast(pl.Int8).alias("regime_trend"),
                pl.lit(0).cast(pl.Int8).alias("regime_vol"),
                pl.lit(1).cast(pl.Int8).alias("regime_liquidity"),
            ])
            return df

        ret = regime_daily["mkt_ret_sma20"].to_numpy()
        vol = regime_daily["mkt_vol_sma20"].fill_null(0).to_numpy()

        ret_q33 = np.nanpercentile(ret, 33)
        ret_q66 = np.nanpercentile(ret, 66)
        vol_median = np.nanmedian(vol)

        regime_daily = regime_daily.with_columns([
            pl.when(pl.col("mkt_ret_sma20") > ret_q66)
            .then(pl.lit(4))
            .when(pl.col("mkt_ret_sma20") < ret_q33)
            .then(pl.lit(0))
            .otherwise(pl.lit(2))
            .alias("regime_trend")
            .cast(pl.Int8),

            pl.when(pl.col("mkt_vol_sma20") > vol_median)
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .alias("regime_vol")
            .cast(pl.Int8),
        ])

        regime_map = regime_daily.select(["date", "regime_trend", "regime_vol"])
        for col in ["regime_trend", "regime_vol"]:
            if col in df.columns:
                df = df.drop(col)
        df = df.join(regime_map, on="date", how="left")

        df = self._classify_liquidity_regime(df)

        logger.info("  Using quantile-based fallback regime classification")
        self._log_regime_distribution(regime_daily, [])
        return df

    def _classify_liquidity_regime(self, df: pl.DataFrame) -> pl.DataFrame:
        liq_col = None
        for col in ["mkt_liquidity_sma", "mkt_turnover_sma20", "mkt_total_volume"]:
            if col in df.columns:
                liq_col = col
                break

        if liq_col is None:
            logger.warning("No liquidity column found, assigning default regime_liquidity=1")
            df = df.with_columns(pl.lit(1).cast(pl.Int8).alias("regime_liquidity"))
            return df

        liq_daily = df.group_by("date").agg([
            pl.col(liq_col).first().alias("_liq_val"),
        ]).sort("date").drop_nulls()

        if len(liq_daily) < 60:
            df = df.with_columns(pl.lit(1).cast(pl.Int8).alias("regime_liquidity"))
            return df

        liq_vals = liq_daily["_liq_val"].fill_null(0).to_numpy()
        liq_q33 = np.nanpercentile(liq_vals, 33)
        liq_q66 = np.nanpercentile(liq_vals, 66)

        liq_daily = liq_daily.with_columns(
            pl.when(pl.col("_liq_val") <= liq_q33)
            .then(pl.lit(0))
            .when(pl.col("_liq_val") >= liq_q66)
            .then(pl.lit(2))
            .otherwise(pl.lit(1))
            .alias("regime_liquidity")
            .cast(pl.Int8)
        )

        liq_map = liq_daily.select(["date", "regime_liquidity"])
        if "regime_liquidity" in df.columns:
            df = df.drop("regime_liquidity")
        df = df.join(liq_map, on="date", how="left")

        liq_counts = liq_daily.group_by("regime_liquidity").agg(pl.len().alias("days")).sort("regime_liquidity")
        total = liq_counts["days"].sum()
        logger.info(f"  Liquidity Regime Distribution ({len(liq_daily)} days, col={liq_col}):")
        for row in liq_counts.iter_rows(named=True):
            rid = row["regime_liquidity"]
            days = row["days"]
            pct = days / total * 100
            name = REGIME_LIQUIDITY_NAMES.get(rid, f"liq_{rid}")
            logger.info(f"    liq {rid} ({name:>10s}): {days:4d} days ({pct:5.1f}%)")

        return df

    def _log_regime_distribution(self, regime_daily: pl.DataFrame, features: List[str]):
        if "regime_trend" not in regime_daily.columns:
            return

        counts = regime_daily.group_by("regime_trend").agg(pl.len().alias("days")).sort("regime_trend")
        total = counts["days"].sum()

        logger.info(f"  GMM Regime Distribution ({len(regime_daily)} days, {len(features)} features):")
        for row in counts.iter_rows(named=True):
            rid = row["regime_trend"]
            days = row["days"]
            pct = days / total * 100
            name = REGIME_NAMES.get(rid, f"regime_{rid}")

            subset = regime_daily.filter(pl.col("regime_trend") == rid)
            desc_parts = []
            for f in features[:5]:
                if f in subset.columns:
                    mean_val = subset.select(pl.col(f).mean()).item()
                    if mean_val is not None and np.isfinite(mean_val):
                        desc_parts.append(f"{f.split('_')[-1]}={mean_val:.4f}")

            logger.info(f"    {rid} ({name:>14s}): {days:4d} days ({pct:5.1f}%) | {', '.join(desc_parts)}")

        if "regime_vol" in regime_daily.columns:
            vol_counts = regime_daily.group_by("regime_vol").agg(pl.len().alias("days")).sort("regime_vol")
            for row in vol_counts.iter_rows(named=True):
                days = row["days"]
                pct = days / total * 100
                vol_name = REGIME_VOL_NAMES.get(row["regime_vol"], f"vol_{row['regime_vol']}")
                logger.info(f"    vol {row['regime_vol']} ({vol_name:>10s}): {days:4d} days ({pct:5.1f}%)")

    def _add_stock_regime_features(self, df: pl.DataFrame) -> pl.DataFrame:
        if "close" not in df.columns:
            return df

        exprs = []

        exprs.append(
            pl.col("close").pct_change().over("symbol").alias("return_1d")
        )
        exprs.append(
            pl.col("close").pct_change(5).over("symbol").alias("return_5d")
        )
        exprs.append(
            pl.col("close").pct_change(20).over("symbol").alias("return_20d")
        )

        if "vol" in df.columns and "mavol35" in df.columns:
            exprs.append(
                (pl.col("vol") / (pl.col("mavol35") + 1)).alias("regime_vol_ratio")
            )

        if "adx" in df.columns:
            exprs.append(
                pl.col("adx").rolling_mean(10).over("symbol").alias("regime_adx_sma10")
            )

        if "band_width" in df.columns:
            exprs.append(
                pl.col("band_width").rolling_mean(10).over("symbol").alias("regime_bw_sma10")
            )

        if "mkt_ret_sma20" in df.columns and "return_5d" in df.columns:
            exprs.append(
                (pl.col("return_5d") - pl.col("mkt_ret_sma20")).alias("regime_relative_strength")
            )

        if "mkt_vol_sma20" in df.columns and "vol" in df.columns and "mavol35" in df.columns:
            vol_ratio = pl.col("vol") / (pl.col("mavol35") + 1)
            exprs.append(
                (vol_ratio / (pl.col("mkt_vol_sma20") + 1e-10)).alias("regime_vol_relative")
            )

        if "mkt_ma_short" in df.columns and "mkt_ma_mid" in df.columns:
            exprs.append(
                ((pl.col("mkt_ma_short") - pl.col("mkt_ma_mid")) / (pl.col("mkt_ma_mid") + 1e-10)).alias("regime_trend_strength")
            )

        if "mkt_realized_vol" in df.columns:
            exprs.append(
                pl.col("mkt_realized_vol").alias("regime_market_vol")
            )

        if "mkt_liquidity_sma" in df.columns and "vol" in df.columns:
            exprs.append(
                (pl.col("vol") / (pl.col("mkt_liquidity_sma") + 1e-10)).alias("regime_liquidity_relative")
            )

        if "mkt_breadth_ratio" in df.columns:
            exprs.append(
                pl.col("mkt_breadth_ratio").alias("regime_breadth")
            )

        if exprs:
            df = df.with_columns(exprs)

        return df

    def get_regime_columns(self, df: pl.DataFrame) -> List[str]:
        return [c for c in df.columns if c.startswith("regime_") or c.startswith("mkt_")]

    def save_model(self):
        model_dir = PathGuard.get_project_root() / "storage" / "models" / "regime"
        PathGuard.ensure_dir(model_dir)

        if self._gmm is not None and self._scaler is not None:
            import pickle
            model_data = {
                "gmm": self._gmm,
                "scaler": self._scaler,
                "feature_names": self._feature_names,
                "n_regimes": self.n_regimes,
            }
            model_path = model_dir / "gmm_model.pkl"
            PathGuard.write_bytes(model_path, pickle.dumps(model_data))
            logger.info(f"  GMM regime model saved to {model_path}")

        if self._market_index is not None:
            import pickle
            idx_data = {
                "market_index": self._market_index.to_arrow(),
            }
            idx_path = model_dir / "regime_model.pkl"
            PathGuard.write_bytes(idx_path, pickle.dumps(idx_data))

    def load_model(self) -> bool:
        gmm_path = PathGuard.get_project_root() / "storage" / "models" / "regime" / "gmm_model.pkl"
        if gmm_path.exists():
            import pickle
            model_data = pickle.loads(PathGuard.read_bytes(gmm_path))
            self._gmm = model_data["gmm"]
            self._scaler = model_data["scaler"]
            self._feature_names = model_data["feature_names"]
            self.n_regimes = model_data.get("n_regimes", self.n_regimes)
            logger.info(f"  Loaded GMM regime model ({self._gmm.n_components} components)")
            return True

        idx_path = PathGuard.get_project_root() / "storage" / "models" / "regime" / "regime_model.pkl"
        if idx_path.exists():
            logger.info("  Found legacy MA-cross model (will be replaced on next train)")
            return False

        return False

    def predict_regime(self, df: pl.DataFrame) -> pl.DataFrame:
        if self._gmm is None or self._scaler is None:
            logger.warning("No GMM model loaded, running full build")
            return self.build(df)

        df = df.sort(["symbol", "date"])
        df = self._add_market_features(df)

        if not all(f in df.columns for f in self._feature_names):
            logger.warning("Missing features for GMM prediction, running full build")
            return self.build(df)

        regime_daily = df.group_by("date").agg([
            pl.col(f).first().alias(f) for f in self._feature_names
        ]).sort("date").drop_nulls()

        X = regime_daily.select(self._feature_names).fill_null(0).to_numpy()
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = self._scaler.transform(X)
        labels = self._gmm.predict(X_scaled)

        regime_daily = regime_daily.with_columns(
            pl.Series("regime_trend", labels).cast(pl.Int8)
        )

        regime_map = regime_daily.select(["date", "regime_trend"])
        if "regime_trend" in df.columns:
            df = df.drop("regime_trend")
        df = df.join(regime_map, on="date", how="left")

        if "mkt_vol_sma20" in df.columns:
            vol_median = df.select(pl.col("mkt_vol_sma20").median()).item()
            df = df.with_columns(
                pl.when(pl.col("mkt_vol_sma20") > vol_median)
                .then(pl.lit(1))
                .otherwise(pl.lit(0))
                .alias("regime_vol")
                .cast(pl.Int8)
            )

        df = self._classify_liquidity_regime(df)

        df = self._add_stock_regime_features(df)
        return df
