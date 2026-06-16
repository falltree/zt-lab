"""Regime Map - 市场状态映射。

基于市场收益结构划分市场状态:
- bull: 20d_return > 8% AND 60d_return > 0
- bear: 20d_return < -8% AND 60d_return < 0
- sideways: abs(20d_return) < 5% AND 20d_std < threshold
- volatile: 其他（高波动但无明确趋势）

数据源优先级:
1. Raw daily数据 (close价格, 2014~2026, 最完整)
2. Label数据 (future_return_1d截面中位数, 2025~2026)
3. CS因子截面分散度 (降级方案)
"""
import polars as pl
import numpy as np
from typing import Dict, Optional
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("regime_map", "trainhub")

BULL_RETURN_THRESHOLD = 0.04
BEAR_RETURN_THRESHOLD = -0.04
SIDEWAYS_THRESHOLD = 0.02
VOLATILE_STD_THRESHOLD = 0.012


class RegimeMap:
    """市场状态映射器"""

    REGIME_TYPES = ["bull", "bear", "sideways", "volatile"]

    @classmethod
    def build_from_cs(cls, cs_df: pl.DataFrame = None,
                      label_df: pl.DataFrame = None) -> Dict[str, str]:
        """构建regime map。

        优先使用raw daily数据计算市场收益，其次用label数据，最后用CS因子。
        返回: {date_str: regime_name}
        """
        regime_map = cls._build_from_raw()
        if regime_map:
            return regime_map

        if label_df is not None and not label_df.is_empty():
            regime_map = cls._build_from_label(label_df)
            if regime_map:
                return regime_map

        if cs_df is not None and not cs_df.is_empty():
            return cls._build_from_cs_factors(cs_df)

        return {}

    @classmethod
    def _build_from_raw(cls) -> Dict[str, str]:
        """基于raw daily数据的close价格计算市场收益推断regime。

        使用全市场等权日收益作为市场收益代理，
        计算滚动20d/60d收益和20d收益波动率来划分regime。
        """
        raw_path = PathGuard.get_raw_path("daily")
        if not raw_path.exists():
            return {}

        try:
            year_dirs = sorted([d for d in raw_path.iterdir()
                                if d.is_dir() and d.name.startswith("year=")])
            if not year_dirs:
                return {}

            dfs = []
            for year_dir in year_dirs:
                month_dirs = sorted([d for d in year_dir.iterdir()
                                     if d.is_dir() and d.name.startswith("month=")])
                for month_dir in month_dirs:
                    data_file = month_dir / "data.parquet"
                    if data_file.exists():
                        try:
                            part = PathGuard.read_parquet(data_file, hive_partitioning=False)
                            if "close" in part.columns and "date" in part.columns and "symbol" in part.columns:
                                dfs.append(part.select(["date", "symbol", "close"]))
                        except Exception:
                            continue

            if not dfs:
                return {}

            df = pl.concat(dfs)
            del dfs

            df = df.sort(["symbol", "date"])
            df = df.with_columns(
                pl.col("close").pct_change().over("symbol").alias("daily_ret")
            )
            df = df.filter(
                pl.col("daily_ret").is_not_null()
                & (pl.col("daily_ret").abs() < 0.2)
            )

            market_ret = (df
                          .group_by("date")
                          .agg([
                              pl.col("daily_ret").mean().alias("market_ret"),
                              pl.col("daily_ret").std().alias("market_ret_std"),
                              pl.col("daily_ret").median().alias("market_ret_med"),
                          ])
                          .sort("date"))

            del df

            if market_ret.is_empty() or market_ret.height < 60:
                return {}

            dates = market_ret["date"].to_list()
            rets = market_ret["market_ret"].fill_null(0.0).to_numpy()

            rolling_20d_ret = cls._rolling_sum(rets, 20)
            rolling_60d_ret = cls._rolling_sum(rets, 60)
            rolling_20d_std = cls._rolling_std(rets, 20)

            regime_map = {}
            for i, date in enumerate(dates):
                r20 = rolling_20d_ret[i]
                r60 = rolling_60d_ret[i]
                std20 = rolling_20d_std[i]

                if np.isnan(r20) or np.isnan(std20):
                    regime_map[str(date)] = "sideways"
                    continue

                if r20 > BULL_RETURN_THRESHOLD and r60 > 0:
                    regime_map[str(date)] = "bull"
                elif r20 < BEAR_RETURN_THRESHOLD and r60 < 0:
                    regime_map[str(date)] = "bear"
                elif abs(r20) < SIDEWAYS_THRESHOLD and std20 < VOLATILE_STD_THRESHOLD:
                    regime_map[str(date)] = "sideways"
                elif std20 >= VOLATILE_STD_THRESHOLD:
                    regime_map[str(date)] = "volatile"
                else:
                    regime_map[str(date)] = "sideways"

            n_bull = sum(1 for v in regime_map.values() if v == "bull")
            n_bear = sum(1 for v in regime_map.values() if v == "bear")
            n_side = sum(1 for v in regime_map.values() if v == "sideways")
            n_vol = sum(1 for v in regime_map.values() if v == "volatile")
            logger.info(f"Regime map from raw: bull={n_bull} bear={n_bear} "
                        f"sideways={n_side} volatile={n_vol}")

            return regime_map

        except Exception as e:
            logger.warning(f"Failed to build regime map from raw data: {e}")
            return {}

    @classmethod
    def _build_from_label(cls, label_df: pl.DataFrame) -> Dict[str, str]:
        """基于label数据的市场收益推断regime。"""
        ret_col = None
        for col in ["future_return_1d", "excess_return_1d"]:
            if col in label_df.columns:
                ret_col = col
                break

        if ret_col is None:
            return {}

        market_ret = (label_df
                      .group_by("date")
                      .agg(pl.col(ret_col).median().alias("market_ret"))
                      .sort("date"))

        if market_ret.is_empty() or market_ret.height < 20:
            return {}

        dates = market_ret["date"].to_list()
        rets = market_ret["market_ret"].fill_null(0.0).to_numpy()

        rolling_20d_ret = cls._rolling_sum(rets, 20)
        rolling_60d_ret = cls._rolling_sum(rets, 60)
        rolling_20d_std = cls._rolling_std(rets, 20)

        regime_map = {}
        for i, date in enumerate(dates):
            r20 = rolling_20d_ret[i]
            r60 = rolling_60d_ret[i]
            std20 = rolling_20d_std[i]

            if np.isnan(r20) or np.isnan(std20):
                regime_map[str(date)] = "sideways"
                continue

            if r20 > BULL_RETURN_THRESHOLD and r60 > 0:
                regime_map[str(date)] = "bull"
            elif r20 < BEAR_RETURN_THRESHOLD and r60 < 0:
                regime_map[str(date)] = "bear"
            elif abs(r20) < SIDEWAYS_THRESHOLD and std20 < VOLATILE_STD_THRESHOLD:
                regime_map[str(date)] = "sideways"
            elif std20 >= VOLATILE_STD_THRESHOLD:
                regime_map[str(date)] = "volatile"
            else:
                regime_map[str(date)] = "sideways"

        n_bull = sum(1 for v in regime_map.values() if v == "bull")
        n_bear = sum(1 for v in regime_map.values() if v == "bear")
        n_side = sum(1 for v in regime_map.values() if v == "sideways")
        n_vol = sum(1 for v in regime_map.values() if v == "volatile")
        logger.info(f"Regime map from label: bull={n_bull} bear={n_bear} "
                    f"sideways={n_side} volatile={n_vol}")

        return regime_map

    @classmethod
    def _build_from_cs_factors(cls, cs_df: pl.DataFrame) -> Dict[str, str]:
        """基于CS因子数据的截面分散度推断regime（降级方案）。"""
        factor_cols = [c for c in cs_df.columns
                       if c not in ("symbol", "date", "regime_trend")
                       and cs_df[c].dtype in (pl.Float32, pl.Float64)]

        if not factor_cols:
            dates = sorted(cs_df["date"].unique().to_list())
            return {str(d): "sideways" for d in dates}

        regime_map = {}
        dates = sorted(cs_df["date"].unique().to_list())

        for date in dates:
            day = cs_df.filter(pl.col("date") == date)
            if day.is_empty():
                regime_map[str(date)] = "sideways"
                continue

            disp_vals = []
            for col in factor_cols[:5]:
                vals = day[col].drop_nulls()
                if len(vals) > 50:
                    q75 = float(vals.quantile(0.75))
                    q25 = float(vals.quantile(0.25))
                    med = float(vals.median())
                    if abs(med) > 1e-8:
                        disp_vals.append((q75 - q25) / abs(med))

            if not disp_vals:
                regime_map[str(date)] = "sideways"
                continue

            avg_disp = float(np.mean(disp_vals))
            if avg_disp > 2.0:
                regime_map[str(date)] = "volatile"
            else:
                regime_map[str(date)] = "sideways"

        return regime_map

    @staticmethod
    def _rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
        result = np.full_like(arr, np.nan, dtype=float)
        if len(arr) < window:
            return result
        cumsum = np.cumsum(arr)
        result[window - 1:] = cumsum[window - 1:] - np.concatenate([[0], cumsum[:-window]])
        return result

    @staticmethod
    def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
        result = np.full_like(arr, np.nan, dtype=float)
        for i in range(window - 1, len(arr)):
            result[i] = np.std(arr[i - window + 1:i + 1])
        return result

    @classmethod
    def save(cls, regime_map: Dict[str, str], path: Optional[str] = None):
        """保存regime map"""
        import json
        save_path = PathGuard.get_project_root() / "storage" / "regime_map"
        PathGuard.ensure_dir(save_path)
        file_path = save_path / "regime_map.json"
        PathGuard.write_bytes(file_path, json.dumps(regime_map, indent=2).encode("utf-8"))
        logger.info(f"Regime map saved: {len(regime_map)} dates")

    @classmethod
    def load(cls) -> Dict[str, str]:
        """加载regime map"""
        import json
        file_path = PathGuard.get_project_root() / "storage" / "regime_map" / "regime_map.json"
        if not file_path.exists():
            return {}
        return json.loads(PathGuard.read_bytes(file_path).decode("utf-8"))
