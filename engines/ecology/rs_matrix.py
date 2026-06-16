"""RS Matrix Engine — 相对强弱矩阵引擎。

核心功能:
1. 计算指数间的相对强弱比率（RS Ratio）
2. 计算RS的z-score（标准化）
3. 计算RS的趋势和加速度
4. 缓存到 storage/ecology/rs_matrix/

RS矩阵是Civilization Router的核心:
- small_vs_large > 1.08 → Hunter扩张
- growth_vs_value上升 → Risk-On
- tech_vs_defensive上升 → 科技主升浪
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import date, timedelta

from core.path_guard import PathGuard
from core.logger import Logger
from engines.ecology.index_classifier import (
    RS_PAIRS, INDEX_REGISTRY, get_ecology_indices
)

logger = Logger.get_logger("rs_matrix", "datahub")

RS_SMOOTH_WINDOW = 20
RS_MOMENTUM_WINDOW = 5
RS_ZSCORE_WINDOW = 120


class RSMatrixEngine:
    """相对强弱矩阵引擎"""

    @classmethod
    def rebuild(cls) -> Dict:
        """全量重建RS矩阵。"""
        logger.info("RS Matrix Engine: rebuild started")

        from engines.ecology.index_raw_engine import IndexRawEngine

        all_index_data = IndexRawEngine.load_index_data()
        if all_index_data is None or all_index_data.is_empty():
            logger.warning("No index data available for RS matrix")
            return {"status": "error", "message": "no index data"}

        close_pivot = cls._pivot_close(all_index_data)
        if close_pivot is None or close_pivot.is_empty():
            return {"status": "error", "message": "pivot failed"}

        rs_results = cls._compute_all_rs(close_pivot)

        output_dir = PathGuard.get_project_root() / "storage" / "ecology" / "rs_matrix"
        PathGuard.ensure_dir(output_dir)
        PathGuard.write_parquet(rs_results, output_dir / "rs_matrix.parquet")

        n_pairs = len(RS_PAIRS)
        n_days = rs_results.height
        date_range = (str(rs_results["date"].min()), str(rs_results["date"].max()))

        logger.info(f"RS Matrix Engine: rebuild complete - {n_pairs} pairs, "
                     f"{n_days} days, {date_range[0]} ~ {date_range[1]}")

        return {
            "status": "ok",
            "n_pairs": n_pairs,
            "n_days": n_days,
            "date_range": date_range,
        }

    @classmethod
    def update(cls, last_date: str = None) -> Dict:
        """增量更新RS矩阵。"""
        output_dir = PathGuard.get_project_root() / "storage" / "ecology" / "rs_matrix"
        rs_file = output_dir / "rs_matrix.parquet"

        if not rs_file.exists():
            return cls.rebuild()

        return cls.rebuild()

    @classmethod
    def load(cls) -> Optional[pl.DataFrame]:
        """加载RS矩阵缓存。"""
        rs_file = (PathGuard.get_project_root() / "storage" / "ecology" / "rs_matrix"
                   / "rs_matrix.parquet")
        if not rs_file.exists():
            return None
        return PathGuard.read_parquet(str(rs_file))

    @classmethod
    def get_latest_signals(cls) -> Dict[str, Dict]:
        """获取最新的RS信号（长格式兼容）。"""
        rs_data = cls.load()
        if rs_data is None or rs_data.is_empty():
            return {}

        latest_date = rs_data["date"].max()
        latest = rs_data.filter(pl.col("date") == latest_date)
        if latest.is_empty():
            return {}

        date_val = str(latest_date)
        result = {"date": date_val, "signals": {}}

        for row in latest.iter_rows(named=True):
            pair_name = row.get("pair_name")
            if pair_name is None:
                continue
            result["signals"][pair_name] = {
                "value": round(float(row["value"]), 4) if row.get("value") is not None else 0.0,
                "zscore": round(float(row["zscore"]), 4) if row.get("zscore") is not None else 0.0,
                "trend": round(float(row["trend"]), 4) if row.get("trend") is not None else 0.0,
                "accel": round(float(row["accel"]), 4) if row.get("accel") is not None else 0.0,
            }

        return result

    @classmethod
    def get_risk_vector(cls, date_str: str = None) -> Dict[str, float]:
        """获取指定日期的风险偏好向量（长格式兼容）。"""
        rs_data = cls.load()
        if rs_data is None or rs_data.is_empty():
            return {}

        if date_str:
            from engines.ecology.index_raw_engine import IndexRawEngine
            target_d = IndexRawEngine._parse_date(date_str)
            if target_d:
                rows = rs_data.filter(pl.col("date") == target_d)
            else:
                rows = rs_data.filter(pl.col("date") == date_str)
        else:
            latest_date = rs_data["date"].max()
            rows = rs_data.filter(pl.col("date") == latest_date)

        if rows.is_empty():
            return {}

        risk_signal_map = {
            "small_vs_large": "smallcap_strength",
            "growth_vs_value": "growth_strength",
            "small_growth_vs_large_value": "growth_strength",
            "tech_vs_defensive": "tech_strength",
            "chip_vs_dividend": "tech_strength",
            "microcap_vs_midcap": "microcap_mania",
            "fintech_vs_hs300": "ai_cycle",
            "energy_metal_vs_dividend": "resource_cycle",
            "kc50_vs_hs300": "tech_strength",
        }

        defensive_pairs = {"tech_vs_defensive", "chip_vs_dividend", "energy_metal_vs_dividend"}

        vector = {}
        for row in rows.iter_rows(named=True):
            pair_name = row.get("pair_name")
            zscore_val = row.get("zscore")
            if pair_name is None or zscore_val is None:
                continue
            val = float(zscore_val)

            if pair_name in risk_signal_map:
                signal_name = risk_signal_map[pair_name]
                if signal_name not in vector:
                    vector[signal_name] = val
                else:
                    vector[signal_name] = (vector[signal_name] + val) / 2

            if pair_name in defensive_pairs:
                neg_val = -val
                if "defensive_strength" not in vector:
                    vector["defensive_strength"] = neg_val
                else:
                    vector["defensive_strength"] = (vector["defensive_strength"] + neg_val) / 2

        for k in vector:
            vector[k] = round(vector[k], 4)

        return vector

    @classmethod
    def _pivot_close(cls, index_data: pl.DataFrame) -> Optional[pl.DataFrame]:
        """将close数据透视为 date × index_code 的宽表。"""
        if "close" not in index_data.columns:
            return None

        pivot = index_data.pivot(
            values="close",
            index="date",
            columns="index_code",
            aggregate_function="first",
        ).sort("date")

        return pivot

    @classmethod
    def _compute_all_rs(cls, close_pivot: pl.DataFrame) -> pl.DataFrame:
        """计算所有RS配对。"""
        dates = close_pivot["date"].to_list()
        result_rows = []

        for pair_name, (num_code, den_code, desc) in RS_PAIRS.items():
            if num_code not in close_pivot.columns or den_code not in close_pivot.columns:
                logger.warning(f"RS pair {pair_name}: missing {num_code} or {den_code}")
                continue

            num_series = close_pivot[num_code].to_list()
            den_series = close_pivot[den_code].to_list()

            rs_values = []
            for n, d in zip(num_series, den_series):
                if n is not None and d is not None and d > 0:
                    rs_values.append(n / d)
                else:
                    rs_values.append(None)

            rs_smooth = cls._smooth(rs_values, RS_SMOOTH_WINDOW)
            rs_zscore = cls._rolling_zscore(rs_smooth, RS_ZSCORE_WINDOW)
            rs_trend = cls._momentum(rs_smooth, RS_MOMENTUM_WINDOW)
            rs_accel = cls._acceleration(rs_smooth, RS_MOMENTUM_WINDOW)

            for i, dt in enumerate(dates):
                if rs_smooth[i] is None:
                    continue
                result_rows.append({
                    "date": dt,
                    "pair_name": pair_name,
                    "description": desc,
                    "numerator": num_code,
                    "denominator": den_code,
                    "value": round(rs_smooth[i], 6) if rs_smooth[i] is not None else None,
                    "zscore": round(rs_zscore[i], 4) if rs_zscore[i] is not None else None,
                    "trend": round(rs_trend[i], 4) if rs_trend[i] is not None else None,
                    "accel": round(rs_accel[i], 4) if rs_accel[i] is not None else None,
                })

        if not result_rows:
            return pl.DataFrame()

        return pl.DataFrame(result_rows).sort(["date", "pair_name"])

    @classmethod
    def _smooth(cls, values: List, window: int) -> List:
        """EMA平滑。"""
        result = []
        alpha = 2.0 / (window + 1)
        prev = None
        for v in values:
            if v is None:
                result.append(None)
                continue
            if prev is None:
                prev = v
            else:
                prev = alpha * v + (1 - alpha) * prev
            result.append(prev)
        return result

    @classmethod
    def _rolling_zscore(cls, values: List, window: int) -> List:
        """滚动z-score。"""
        result = []
        clean_vals = [v for v in values if v is not None]
        for i, v in enumerate(values):
            if v is None:
                result.append(None)
                continue
            start = max(0, i - window)
            window_vals = [values[j] for j in range(start, i + 1) if values[j] is not None]
            if len(window_vals) < 10:
                result.append(0.0)
                continue
            mean = np.mean(window_vals)
            std = np.std(window_vals)
            if std < 1e-8:
                result.append(0.0)
            else:
                result.append(float((v - mean) / std))
        return result

    @classmethod
    def _momentum(cls, values: List, window: int) -> List:
        """动量（变化率）。"""
        result = []
        for i, v in enumerate(values):
            if v is None:
                result.append(None)
                continue
            lookback = max(0, i - window)
            lb_val = values[lookback]
            if lb_val is None or lb_val == 0:
                result.append(0.0)
            else:
                result.append(float((v - lb_val) / abs(lb_val)))
        return result

    @classmethod
    def _acceleration(cls, values: List, window: int) -> List:
        """加速度（动量的变化率）。"""
        mom = cls._momentum(values, window)
        result = []
        for i, v in enumerate(mom):
            if v is None:
                result.append(None)
                continue
            lookback = max(0, i - window)
            lb_val = mom[lookback]
            if lb_val is None:
                result.append(0.0)
            else:
                result.append(float(v - lb_val))
        return result
