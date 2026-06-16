"""
PredictionStore — 预测数据查询接口
为 Web/API 层提供统一的预测数据读取服务。
"""
import json
from typing import Dict, List, Optional

import numpy as np
import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("prediction_store", "trainhub")

REGIME_NAMES = {0: "bear", 1: "sideways", 2: "bull"}


class PredictionStore:

    def __init__(self):
        self._pred_root = PathGuard.get_project_root() / "storage" / "predictions"
        self._live_monitor_root = PathGuard.get_project_root() / "storage" / "live_monitor"
        self._audit_root = PathGuard.get_project_root() / "storage" / "online_learning" / "prediction_audit"

    # ================================================================
    # 日期相关
    # ================================================================
    def get_available_dates(self) -> List[str]:
        """获取所有有预测数据的日期列表（升序）"""
        if not self._pred_root.exists():
            return []
        dates = []
        for item in self._pred_root.iterdir():
            if item.is_dir() and not item.name.startswith("."):
                # 检查是否有 top20.parquet 或 predictions.parquet
                if (item / "top20.parquet").exists() or (item / "predictions.parquet").exists():
                    dates.append(item.name)
        return sorted(dates)

    def get_latest_date(self) -> Optional[str]:
        """获取最新预测日期"""
        dates = self.get_available_dates()
        return dates[-1] if dates else None

    # ================================================================
    # Top20
    # ================================================================
    def get_top20(self, date_str: str, n: int = 20) -> Optional[pl.DataFrame]:
        """获取指定日期的 Top N 预测 (自动补充名称/收盘价/大小盘/行业/概念)"""
        top20_path = self._pred_root / date_str / "top20.parquet"
        df = None
        if top20_path.exists():
            df = PathGuard.read_parquet(top20_path)

        if df is None or df.is_empty():
            alt_path = self._pred_root / "top20" / f"{date_str}.parquet"
            if alt_path.exists():
                df = PathGuard.read_parquet(alt_path)

        if df is None or df.is_empty():
            return None

        df = df.head(n)

        if "name" not in df.columns or df["name"].is_null().any():
            from engines.universe.universe_engine import UniverseEngine
            name_map = UniverseEngine.get_name_map()
            symbols = df["symbol"].to_list()
            names = [name_map.get(s, s) for s in symbols]
            df = df.with_columns(pl.Series("name", names))

        if "close" not in df.columns:
            pred_path = self._pred_root / date_str / "predictions.parquet"
            if pred_path.exists():
                try:
                    pred_df = pl.scan_parquet(str(pred_path)).select(["symbol", "close"]).collect(streaming=True)
                    df = df.join(pred_df, on="symbol", how="left")
                except Exception:
                    pass

        df = self._enrich_with_metadata(df)

        return df

    def _enrich_with_metadata(self, df: pl.DataFrame) -> pl.DataFrame:
        """为Top20补充大小盘分类/行业/概念归属。"""
        try:
            from engines.ecology.metadata_engine import MetadataEngine
            meta = MetadataEngine.load_stock_meta()
            if meta is None:
                return df

            symbols = df["symbol"].to_list()
            meta_cols = ["symbol"]
            if "size_class" not in df.columns and "size_class" in meta.columns:
                meta_cols.append("size_class")
            if "industry_name" not in df.columns and "industry_name" in meta.columns:
                meta_cols.append("industry_name")
            if "in_hs300" not in df.columns and "in_hs300" in meta.columns:
                meta_cols.append("in_hs300")
            if "in_zz1000" not in df.columns and "in_zz1000" in meta.columns:
                meta_cols.append("in_zz1000")
            if "float_market_cap" not in df.columns and "float_market_cap" in meta.columns:
                meta_cols.append("float_market_cap")

            if len(meta_cols) <= 1:
                return df

            meta_subset = meta.filter(pl.col("symbol").is_in(symbols)).select(meta_cols)
            df = df.join(meta_subset, on="symbol", how="left")
        except Exception:
            pass

        try:
            from engines.ecology.theme_engine import ThemeEngine
            theme_map = ThemeEngine.load_theme_exposure()
            if theme_map is not None and not theme_map.is_empty():
                symbols = df["symbol"].to_list()
                theme_cols = [c for c in theme_map.columns if c.startswith("theme_")]
                if theme_cols:
                    top_themes = []
                    theme_subset = theme_map.filter(pl.col("symbol").is_in(symbols))
                    for sym in symbols:
                        matched = theme_subset.filter(pl.col("symbol") == sym)
                        if not matched.is_empty():
                            row = matched.row(0, named=True)
                            scored = [(c.replace("theme_", ""), float(row[c] or 0)) for c in theme_cols]
                            scored.sort(key=lambda x: x[1], reverse=True)
                            top2 = [f"{name}" for name, score in scored[:2] if score > 0.1]
                            top_themes.append(",".join(top2) if top_themes else "")
                        else:
                            top_themes.append("")

                    if "top_themes" not in df.columns:
                        df = df.with_columns(pl.Series("top_themes", top_themes))
        except Exception:
            pass

        return df

    # ================================================================
    # 全量预测
    # ================================================================
    def get_predictions(self, date_str: str) -> Optional[pl.DataFrame]:
        """获取指定日期的全量预测数据"""
        pred_path = self._pred_root / date_str / "predictions.parquet"
        if pred_path.exists():
            return PathGuard.read_parquet(pred_path)

        # 回退到 snapshots
        snap_path = self._pred_root / "snapshots" / f"{date_str}.parquet"
        if snap_path.exists():
            return PathGuard.read_parquet(snap_path)

        return None

    # ================================================================
    # Meta
    # ================================================================
    def get_meta(self, date_str: str) -> Optional[dict]:
        """获取指定日期的预测元信息"""
        meta_path = self._pred_root / date_str / "meta.json"
        if not meta_path.exists():
            return None
        try:
            data = json.loads(PathGuard.read_bytes(meta_path).decode("utf-8"))
            return data
        except Exception as e:
            logger.warning(f"Failed to read meta for {date_str}: {e}")
            return None

    # ================================================================
    # 诊断
    # ================================================================
    def get_prediction_diagnostics(self, date_str: str) -> Optional[dict]:
        """获取指定日期的预测分布诊断 — flat format for API/CLI/Web"""
        df = self.get_predictions(date_str)
        if df is None or df.is_empty():
            return None

        if "score" not in df.columns:
            return None

        scores = df["score"].drop_nulls().to_numpy()
        if len(scores) == 0:
            return None

        scores = scores.astype(np.float64)
        scores_clean = scores[~np.isnan(scores)]
        if len(scores_clean) == 0:
            return None

        score_mean = float(np.mean(scores_clean))
        score_std = float(np.std(scores_clean))
        score_min = float(np.min(scores_clean))
        score_max = float(np.max(scores_clean))
        score_range = score_max - score_min

        p10 = float(np.percentile(scores_clean, 10))
        p25 = float(np.percentile(scores_clean, 25))
        p50 = float(np.percentile(scores_clean, 50))
        p75 = float(np.percentile(scores_clean, 75))
        p90 = float(np.percentile(scores_clean, 90))
        iqr = p75 - p25

        top20_scores = sorted(scores_clean, reverse=True)[:20]
        bottom20_scores = sorted(scores_clean)[:20]
        top20_mean = float(np.mean(top20_scores))
        bottom20_mean = float(np.mean(bottom20_scores))
        top_bottom_gap = top20_mean - bottom20_mean
        top20_score_std = float(np.std(top20_scores)) if len(top20_scores) > 1 else 0.0

        is_healthy = score_std > 1e-4 and top_bottom_gap > 1e-4

        # Regime distribution
        regime_dist = {}
        if "regime_trend" in df.columns:
            regime_counts = df.group_by("regime_trend").len()
            total = len(df)
            for row in regime_counts.iter_rows(named=True):
                regime_id = row.get("regime_trend")
                if regime_id is not None:
                    name_map = {0: "squeeze", 1: "strong_trend", 2: "weak_trend", 3: "panic", 4: "momentum", 5: "reversal"}
                    name = name_map.get(int(regime_id), f"regime_{regime_id}")
                    regime_dist[name] = row["len"] / total

        return {
            "n_stocks": len(scores_clean),
            "score_mean": score_mean,
            "score_std": score_std,
            "score_min": score_min,
            "score_max": score_max,
            "score_range": score_range,
            "score_iqr": iqr,
            "p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90,
            "top20_mean": top20_mean,
            "bottom20_mean": bottom20_mean,
            "top_bottom_gap": top_bottom_gap,
            "top20_score_std": top20_score_std,
            "is_healthy": is_healthy,
            "regime_distribution": regime_dist,
        }

    # ================================================================
    # Regime
    # ================================================================
    def get_regime_summary(self, date_str: str) -> Optional[dict]:
        """获取指定日期的 Regime 摘要"""
        meta = self.get_meta(date_str)
        df = self.get_predictions(date_str)

        if df is None or df.is_empty():
            # 尝试从 meta 获取 regime 信息
            if meta and "regime_weights" in meta:
                return {
                    "date": date_str,
                    "regime_weights": meta["regime_weights"],
                    "regime_distribution": {},
                }
            return None

        summary = {"date": date_str}

        # Regime 分布
        if "regime_trend" in df.columns:
            regime_counts = df.group_by("regime_trend").len()
            total = len(df)
            regime_dist = {}
            for row in regime_counts.iter_rows(named=True):
                regime_id = int(row["regime_trend"])
                name_map = {0: "squeeze", 1: "strong_trend", 2: "weak_trend", 3: "panic", 4: "momentum", 5: "reversal"}
                regime_name = name_map.get(regime_id, f"regime_{regime_id}")
                regime_dist[regime_name] = row["len"] / total
            summary["regime_distribution"] = regime_dist

            # 主导 regime
            if not regime_counts.is_empty():
                dominant = regime_counts.sort("len", descending=True).row(0, named=True)
                dominant_id = int(dominant["regime_trend"])
                name_map = {0: "squeeze", 1: "strong_trend", 2: "weak_trend", 3: "panic", 4: "momentum", 5: "reversal"}
                summary["dominant_regime"] = name_map.get(dominant_id, f"regime_{dominant_id}")

        # Regime weights from meta
        if meta and "regime_weights" in meta:
            summary["regime_weights"] = meta["regime_weights"]

        return summary

    # ================================================================
    # IC Trend
    # ================================================================
    def get_ic_trend(self, n_days: int = 30) -> Optional[pl.DataFrame]:
        """获取 IC 趋势数据"""
        # 尝试从 prediction_audit 读取
        if not self._audit_root.exists():
            return self._compute_ic_from_matured(n_days)

        audit_files = sorted(self._audit_root.glob("*.json"))
        if not audit_files:
            return self._compute_ic_from_matured(n_days)

        rows = []
        for f in audit_files[-n_days:]:
            try:
                data = json.loads(PathGuard.read_bytes(f).decode("utf-8"))
                rows.append({
                    "date": data.get("date", f.stem),
                    "ic": data.get("ic", 0),
                    "icir": data.get("icir", 0),
                    "hit_rate": data.get("hit_rate", 0),
                    "top20_return": data.get("top20_return", 0),
                })
            except Exception:
                continue

        if not rows:
            return self._compute_ic_from_matured(n_days)

        return pl.DataFrame(rows)

    def _compute_ic_from_matured(self, n_days: int = 30) -> Optional[pl.DataFrame]:
        """从 matured labels 计算 IC 趋势"""
        matured_dir = PathGuard.get_project_root() / "storage" / "online_learning" / "matured_labels"
        if not matured_dir.exists():
            return None

        files = sorted(matured_dir.glob("*.parquet"))
        if not files:
            return None

        rows = []
        for f in files[-n_days:]:
            try:
                df = PathGuard.read_parquet(f)
                if df is None or df.is_empty():
                    continue
                if "score" not in df.columns or "excess_return_5d" not in df.columns:
                    continue

                valid = df.filter(
                    pl.col("score").is_not_null() & pl.col("excess_return_5d").is_not_null()
                )
                if len(valid) < 30:
                    continue

                ic = valid.select(pl.corr("score", "excess_return_5d")).item()
                date_val = str(valid["date"][0])[:10] if "date" in valid.columns else f.stem

                rows.append({
                    "date": date_val,
                    "ic": float(ic) if ic is not None else 0.0,
                })
            except Exception:
                continue

        if not rows:
            return None

        return pl.DataFrame(rows)
