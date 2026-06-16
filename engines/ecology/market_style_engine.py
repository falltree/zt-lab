"""Market Style Engine V2 — 市场风格指标引擎。

每日市场级风格指标:
1. 大小盘风格: HS300 vs ZZ1000 相对强度
2. 成长价值风格: 成长指数 vs 价值指数
3. 行业扩散: 行业上涨占比
4. 概念扩散: 概念上涨占比
5. 风险偏好: 微盘强度
6. 防御偏好: 红利强度
7. 主题热度: AI/黄金/金融/新能源

输出:
- storage/market/market_style.parquet
"""
import polars as pl
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("market_style_engine", "datahub")

_STYLE_INDEX_MAP = {
    "size_style": {
        "large": "000300",
        "small": "000852",
    },
    "growth_value": {
        "growth": "399296",
        "value": "399295",
    },
    "risk_appetite": {
        "micro": "399303",
        "defensive": "000015",
    },
}

_THEME_INDEX_CODES = {
    "AI": ["399262", "880955"],
    "gold": ["880521"],
    "finance": ["880472"],
    "new_energy": ["880530", "880544"],
}


class MarketStyleEngine:
    """市场风格指标引擎 V2"""

    @classmethod
    def rebuild(cls) -> Dict:
        """全量重建市场风格指标。"""
        logger.info("Market Style Engine V2: rebuild started")

        from engines.ecology.index_raw_engine import IndexRawEngine

        style_data = cls._compute_all_styles()
        if style_data is None or style_data.is_empty():
            return {"status": "error", "message": "failed to compute styles"}

        market_dir = PathGuard.get_project_root() / "storage" / "market"
        PathGuard.ensure_dir(market_dir)
        PathGuard.write_parquet(style_data, market_dir / "market_style.parquet")

        n_days = style_data.height
        date_range = (
            str(style_data["date"].min()),
            str(style_data["date"].max()),
        )

        logger.info(f"Market style saved: {n_days} days, {date_range[0]} ~ {date_range[1]}")

        return {
            "status": "ok",
            "n_days": n_days,
            "date_range": date_range,
        }

    @classmethod
    def _compute_all_styles(cls) -> Optional[pl.DataFrame]:
        """计算所有市场风格指标。"""
        from engines.ecology.index_raw_engine import IndexRawEngine

        index_data = cls._load_style_indices()
        if index_data is None or index_data.is_empty():
            return None

        industry_features = cls._load_sector_features("industry")
        concept_features = cls._load_sector_features("concept")

        theme_heat = cls._compute_theme_heat(index_data)

        rows = []
        dates = sorted(index_data["date"].unique().to_list())

        for target_date in dates:
            day_data = index_data.filter(pl.col("date") == target_date)
            row = {"date": target_date}

            row["size_style"] = cls._compute_relative_strength(day_data, "000300", "000852")
            row["growth_value"] = cls._compute_relative_strength(day_data, "399296", "399295")
            row["risk_appetite"] = cls._compute_relative_strength(day_data, "399303", "000015")

            if industry_features is not None and not industry_features.is_empty():
                ind_day = industry_features.filter(pl.col("date") == target_date)
                if not ind_day.is_empty():
                    total = ind_day.height
                    up = ind_day.filter(pl.col("pct_change") > 0).height
                    row["industry_breadth"] = round(up / max(1, total), 4)
                else:
                    row["industry_breadth"] = None
            else:
                row["industry_breadth"] = None

            if concept_features is not None and not concept_features.is_empty():
                con_day = concept_features.filter(pl.col("date") == target_date)
                if not con_day.is_empty():
                    total = con_day.height
                    up = con_day.filter(pl.col("pct_change") > 0).height
                    row["concept_breadth"] = round(up / max(1, total), 4)
                else:
                    row["concept_breadth"] = None
            else:
                row["concept_breadth"] = None

            for theme_name, heat_val in theme_heat.get(target_date, {}).items():
                row[f"heat_{theme_name}"] = heat_val

            rows.append(row)

        if not rows:
            return None

        all_keys = set()
        for r in rows:
            all_keys.update(r.keys())

        for r in rows:
            for k in all_keys:
                if k not in r:
                    r[k] = None

        return pl.DataFrame(rows, infer_schema_length=len(rows))

    @classmethod
    def _load_style_indices(cls) -> Optional[pl.DataFrame]:
        """加载风格指数数据。"""
        from engines.ecology.index_raw_engine import IndexRawEngine

        all_codes = set()
        for style_map in _STYLE_INDEX_MAP.values():
            all_codes.update(style_map.values())
        for codes in _THEME_INDEX_CODES.values():
            all_codes.update(codes)

        dfs = []
        for code in all_codes:
            df = IndexRawEngine.load_index_data(code)
            if df is not None and not df.is_empty():
                df = df.select(["date", "close"]).with_columns(
                    pl.lit(code).alias("index_code")
                )
                dfs.append(df)

        if not dfs:
            return None

        return pl.concat(dfs)

    @classmethod
    def _load_sector_features(cls, sector_type: str) -> Optional[pl.DataFrame]:
        """加载行业/概念指数每日涨跌数据。"""
        from engines.ecology.index_raw_engine import IndexRawEngine
        from engines.ecology.index_classifier import get_indices_by_type

        indices = get_indices_by_type(sector_type)
        if not indices:
            return None

        dfs = []
        for code in list(indices.keys())[:50]:
            df = IndexRawEngine.load_index_data(code)
            if df is not None and not df.is_empty():
                if "pct_change" not in df.columns and "close" in df.columns:
                    df = df.sort("date").with_columns(
                        pl.col("close").pct_change().over("index_code" if "index_code" in df.columns else pl.lit(1)).alias("pct_change")
                    )
                if "pct_change" in df.columns:
                    dfs.append(df.select(["date", "pct_change"]))

        if not dfs:
            return None

        return pl.concat(dfs)

    @classmethod
    def _compute_relative_strength(cls, day_data: pl.DataFrame,
                                    large_code: str, small_code: str) -> Optional[float]:
        """计算两个指数的相对强度。"""
        large_close = day_data.filter(pl.col("index_code") == large_code)
        small_close = day_data.filter(pl.col("index_code") == small_code)

        if large_close.is_empty() or small_close.is_empty():
            return None

        large_val = large_close["close"][0]
        small_val = small_close["close"][0]

        if large_val is None or small_val is None or large_val == 0:
            return None

        return round(small_val / large_val, 6)

    @classmethod
    def _compute_theme_heat(cls, index_data: pl.DataFrame) -> Dict[date, Dict[str, float]]:
        """计算主题热度。"""
        result = {}

        dates = sorted(index_data["date"].unique().to_list())

        for theme_name, codes in _THEME_INDEX_CODES.items():
            theme_data = index_data.filter(pl.col("index_code").is_in(codes))
            if theme_data.is_empty():
                continue

            theme_daily = theme_data.group_by("date").agg(
                pl.col("close").mean().alias("avg_close")
            ).sort("date")

            theme_daily = theme_daily.with_columns(
                pl.col("avg_close").pct_change().alias("pct_change")
            )

            for row in theme_daily.iter_rows(named=True):
                d = row["date"]
                pct = row.get("pct_change")
                if d not in result:
                    result[d] = {}
                if pct is not None:
                    result[d][theme_name] = round(float(pct) * 100, 4)

        return result

    @classmethod
    def load_latest_style(cls) -> Optional[Dict]:
        """加载最新市场风格指标。"""
        f = PathGuard.get_project_root() / "storage" / "market" / "market_style.parquet"
        if not f.exists():
            return None

        df = PathGuard.read_parquet(str(f))
        if df.is_empty():
            return None

        latest = df.sort("date", descending=True).head(1)
        if latest.is_empty():
            return None

        row = latest.row(0, named=True)
        return {k: v for k, v in row.items() if v is not None}

    @classmethod
    def get_size_style(cls, date_str: str = None) -> str:
        """获取大小盘风格判断。"""
        style = cls.load_latest_style()
        if style is None:
            return "unknown"

        size_val = style.get("size_style")
        if size_val is None:
            return "unknown"

        if size_val > 1.0:
            return "small_cap_favored"
        elif size_val < 0.95:
            return "large_cap_favored"
        else:
            return "balanced"

    @classmethod
    def get_risk_appetite_style(cls, date_str: str = None) -> str:
        """获取风险偏好风格判断。"""
        style = cls.load_latest_style()
        if style is None:
            return "unknown"

        risk_val = style.get("risk_appetite")
        if risk_val is None:
            return "unknown"

        if risk_val > 1.2:
            return "risk_on"
        elif risk_val < 0.9:
            return "risk_off"
        else:
            return "neutral"
