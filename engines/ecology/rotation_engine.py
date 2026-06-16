"""RotationEngine — 板块/概念轮动指标引擎。

核心功能:
1. 板块轮动速度 (rotation_speed): 当日排名 vs 5日前排名的相关系数
2. 顶部板块排名 (top sector ranking by momentum)
3. Cluster级信号 (from SectorCluster)
4. 板块广度 (sector_breadth: momentum_score > 0 的指数数量)

数据来源:
- 优先: MarketFeatureEngine.load()
- 回退: IndexRawEngine (计算20日动量作为momentum_score)

输出:
- storage/market/industry_rotation.parquet
- storage/market/concept_rotation.parquet
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger
from engines.ecology.index_classifier import (
    INDEX_REGISTRY, get_sector_clusters, get_index_meta,
)

logger = Logger.get_logger("rotation_engine", "datahub")

MOMENTUM_WINDOW = 20
ROTATION_LOOKBACK = 5
HOT_SECTOR_THRESHOLD = 0.02

CLUSTER_NAMES = [
    "AI_CLUSTER", "RESOURCE_CLUSTER", "DEFENSIVE_CLUSTER",
    "SMALLCAP_CLUSTER", "NEW_ENERGY_CLUSTER", "MILITARY_CLUSTER",
    "HEALTHCARE_CLUSTER", "CONSUMER_CLUSTER", "SEMICONDUCTOR_CLUSTER",
]


class RotationEngine:

    @classmethod
    def rebuild(cls) -> Dict:
        logger.info("RotationEngine: rebuild started")

        features_df = cls._load_features()
        if features_df is None or features_df.is_empty():
            logger.warning("No feature data available for rotation computation")
            return {"status": "error", "message": "no feature data"}

        industry_result = cls._compute_rotation(features_df, rotation_type="industry")
        concept_result = cls._compute_rotation(features_df, rotation_type="concept")

        output_dir = PathGuard.get_project_root() / "storage" / "market"
        PathGuard.ensure_dir(output_dir)

        status_info = {}

        if industry_result is not None and not industry_result.is_empty():
            PathGuard.write_parquet(industry_result, output_dir / "industry_rotation.parquet")
            status_info["industry_rows"] = industry_result.height
            status_info["industry_date_range"] = (
                str(industry_result["date"].min()),
                str(industry_result["date"].max()),
            )
            logger.info(f"Industry rotation: {industry_result.height} rows saved")

        if concept_result is not None and not concept_result.is_empty():
            PathGuard.write_parquet(concept_result, output_dir / "concept_rotation.parquet")
            status_info["concept_rows"] = concept_result.height
            status_info["concept_date_range"] = (
                str(concept_result["date"].min()),
                str(concept_result["date"].max()),
            )
            logger.info(f"Concept rotation: {concept_result.height} rows saved")

        n_rows = max(
            industry_result.height if industry_result is not None else 0,
            concept_result.height if concept_result is not None else 0,
        )
        all_dates = []
        if industry_result is not None and not industry_result.is_empty():
            all_dates.extend(industry_result["date"].to_list())
        if concept_result is not None and not concept_result.is_empty():
            all_dates.extend(concept_result["date"].to_list())
        date_range = (str(min(all_dates)), str(max(all_dates))) if all_dates else None

        logger.info("RotationEngine: rebuild complete")

        return {
            "status": "ok",
            "n_rows": n_rows,
            "date_range": date_range,
            **status_info,
        }

    @classmethod
    def update(cls) -> Dict:
        return cls.rebuild()

    @classmethod
    def load(cls, rotation_type: str = "industry") -> Optional[pl.DataFrame]:
        output_dir = PathGuard.get_project_root() / "storage" / "market"
        file_path = output_dir / f"{rotation_type}_rotation.parquet"
        if not PathGuard.exists(file_path):
            return None
        return PathGuard.read_parquet(str(file_path))

    @classmethod
    def get_latest_rotation(cls, rotation_type: Optional[str] = None) -> Optional[pl.DataFrame]:
        if rotation_type is not None:
            df = cls.load(rotation_type)
            if df is None or df.is_empty():
                return None
            latest_date = df["date"].max()
            return df.filter(pl.col("date") == latest_date)

        industry_df = cls.load("industry")
        concept_df = cls.load("concept")

        results = []
        for df in [industry_df, concept_df]:
            if df is not None and not df.is_empty():
                latest_date = df["date"].max()
                results.append(df.filter(pl.col("date") == latest_date))

        if not results:
            return None
        return pl.concat(results, how="diagonal_relaxed")

    @classmethod
    def get_top_clusters(cls, n: int = 3) -> List[Dict]:
        latest = cls.get_latest_rotation(rotation_type="industry")
        if latest is None or latest.is_empty():
            return []

        cluster_scores = {}
        for cluster_name in CLUSTER_NAMES:
            if cluster_name in latest.columns:
                vals = latest[cluster_name].to_list()
                if vals and vals[0] is not None:
                    cluster_scores[cluster_name] = float(vals[0])

        sorted_clusters = sorted(cluster_scores.items(), key=lambda x: x[1], reverse=True)

        result = []
        for cluster_name, score in sorted_clusters[:n]:
            cluster_def = get_sector_clusters().get(cluster_name, {})
            result.append({
                "cluster": cluster_name,
                "name": cluster_def.get("name", cluster_name),
                "momentum": score,
            })
        return result

    @classmethod
    def get_sector_context(cls) -> Dict:
        latest = cls.get_latest_rotation(rotation_type="industry")
        if latest is None or latest.is_empty():
            return {}

        row = latest.row(0, named=True)

        top_clusters = cls.get_top_clusters(n=3)

        hot_sectors = []
        for i in range(1, 4):
            code = row.get(f"top{i}_code")
            name = row.get(f"top{i}_name")
            mom = row.get(f"top{i}_momentum")
            if code is not None:
                hot_sectors.append({"code": code, "name": name, "momentum": mom})

        return {
            "rotation_speed": row.get("rotation_speed"),
            "sector_breadth": row.get("sector_breadth"),
            "hot_sector_count": row.get("hot_sector_count"),
            "hot_sectors": hot_sectors,
            "top_clusters": top_clusters,
        }

    @classmethod
    def get_hot_industries(cls, n: int = 5) -> List[Dict]:
        """获取当前最热门的行业（按动量排序）。"""
        latest = cls.get_latest_rotation(rotation_type="industry")
        if latest is None or latest.is_empty():
            return []

        row = latest.row(0, named=True)
        hot = []
        for i in range(1, 11):
            code = row.get(f"top{i}_code")
            name = row.get(f"top{i}_name")
            mom = row.get(f"top{i}_momentum")
            if code is not None and name is not None:
                hot.append({
                    "sector_code": code,
                    "sector_name": name,
                    "momentum": float(mom) if mom is not None else 0.0,
                })
        hot.sort(key=lambda x: x["momentum"], reverse=True)
        return hot[:n]

    @classmethod
    def _load_features(cls) -> Optional[pl.DataFrame]:
        try:
            from engines.ecology.market_feature_engine import MarketFeatureEngine
            features = MarketFeatureEngine.load()
            if features is not None and not features.is_empty():
                logger.info("Loaded features from MarketFeatureEngine")
                return features
        except ImportError:
            logger.info("MarketFeatureEngine not available, computing from IndexRawEngine")

        return cls._compute_features_from_raw()

    @classmethod
    def _compute_features_from_raw(cls) -> Optional[pl.DataFrame]:
        from engines.ecology.index_raw_engine import IndexRawEngine

        raw_data = IndexRawEngine.load_index_data()
        if raw_data is None or raw_data.is_empty():
            logger.warning("No index raw data available")
            return None

        raw_data = raw_data.sort(["index_code", "date"])

        momentum = (
            raw_data
            .with_columns([
                pl.col("close").pct_change(MOMENTUM_WINDOW).over("index_code").alias("momentum_score"),
            ])
            .filter(pl.col("momentum_score").is_not_null())
            .select(["index_code", "date", "momentum_score"])
        )

        if "index_name" in raw_data.columns:
            name_map = raw_data.select(["index_code", "index_name"]).unique(subset=["index_code"])
            momentum = momentum.join(name_map, on="index_code", how="left")
        else:
            momentum = momentum.with_columns(
                pl.col("index_code").map_elements(
                    lambda c: get_index_meta(c).name if get_index_meta(c) else c,
                    return_dtype=pl.Utf8,
                ).alias("index_name"),
            )

        logger.info(f"Computed momentum features for {momentum['index_code'].n_unique()} indices")
        return momentum

    @classmethod
    def _compute_rotation(cls, features_df: pl.DataFrame, rotation_type: str = "industry") -> Optional[pl.DataFrame]:
        if rotation_type == "industry":
            filtered = features_df.filter(
                pl.col("index_code").str.starts_with("881")
            )
        elif rotation_type == "concept":
            filtered = features_df.filter(
                pl.col("index_code").str.starts_with("880")
            )
        else:
            filtered = features_df

        if filtered.is_empty():
            logger.warning(f"No data for rotation_type={rotation_type}")
            return None

        dates = sorted(filtered["date"].unique().to_list())
        if len(dates) < ROTATION_LOOKBACK + 1:
            logger.warning(f"Not enough dates ({len(dates)}) for rotation computation")
            return None

        cluster_defs = get_sector_clusters()
        cluster_code_map: Dict[str, set] = {
            name: info["codes"] for name, info in cluster_defs.items()
        }

        results = []

        for i, target_date in enumerate(dates):
            day_data = filtered.filter(pl.col("date") == target_date).sort("momentum_score", descending=True)

            if day_data.is_empty():
                continue

            ranked = day_data.with_columns(
                pl.col("momentum_score").rank(method="ordinal").alias("rank"),
            )

            rotation_speed = cls._compute_rotation_speed(filtered, target_date, dates, i)

            sector_breadth = day_data.filter(pl.col("momentum_score") > 0).height
            hot_sector_count = day_data.filter(pl.col("momentum_score") > HOT_SECTOR_THRESHOLD).height

            top_indices = day_data.head(3)
            def _safe_get(series, idx):
                try:
                    return series[idx] if idx < len(series) else None
                except (IndexError, KeyError):
                    return None

            top1_code = _safe_get(top_indices["index_code"], 0) if top_indices.height >= 1 else None
            top1_name = _safe_get(top_indices["index_name"], 0) if top_indices.height >= 1 else None
            top1_momentum = _safe_get(top_indices["momentum_score"], 0) if top_indices.height >= 1 else None
            top2_code = _safe_get(top_indices["index_code"], 1) if top_indices.height >= 2 else None
            top2_name = _safe_get(top_indices["index_name"], 1) if top_indices.height >= 2 else None
            top2_momentum = _safe_get(top_indices["momentum_score"], 1) if top_indices.height >= 2 else None
            top3_code = _safe_get(top_indices["index_code"], 2) if top_indices.height >= 3 else None
            top3_name = _safe_get(top_indices["index_name"], 2) if top_indices.height >= 3 else None
            top3_momentum = _safe_get(top_indices["momentum_score"], 2) if top_indices.height >= 3 else None

            cluster_signals = {}
            for cluster_name, codes in cluster_code_map.items():
                cluster_data = day_data.filter(pl.col("index_code").is_in(codes))
                if not cluster_data.is_empty():
                    cluster_signals[cluster_name] = cluster_data["momentum_score"].mean()
                else:
                    cluster_signals[cluster_name] = None

            row_data = {
                "date": target_date,
                "rotation_speed": rotation_speed,
                "sector_breadth": sector_breadth,
                "hot_sector_count": hot_sector_count,
                "top1_code": top1_code,
                "top1_name": top1_name,
                "top1_momentum": top1_momentum,
                "top2_code": top2_code,
                "top2_name": top2_name,
                "top2_momentum": top2_momentum,
                "top3_code": top3_code,
                "top3_name": top3_name,
                "top3_momentum": top3_momentum,
            }
            for cn in CLUSTER_NAMES:
                row_data[cn] = cluster_signals.get(cn)

            results.append(row_data)

        if not results:
            return None

        result_df = pl.DataFrame(results, infer_schema_length=len(results) if results else 0)
        result_df = result_df.sort("date")

        logger.info(f"Computed {rotation_type} rotation: {result_df.height} days")
        return result_df

    @classmethod
    def _compute_rotation_speed(
        cls,
        filtered: pl.DataFrame,
        target_date,
        dates: list,
        date_index: int,
    ) -> Optional[float]:
        lookback_index = date_index - ROTATION_LOOKBACK
        if lookback_index < 0:
            return None

        lookback_date = dates[lookback_index]

        today_data = filtered.filter(pl.col("date") == target_date)
        past_data = filtered.filter(pl.col("date") == lookback_date)

        if today_data.is_empty() or past_data.is_empty():
            return None

        today_ranked = today_data.select(["index_code", "momentum_score"]).with_columns(
            pl.col("momentum_score").rank(method="ordinal").alias("rank_today"),
        )
        past_ranked = past_data.select(["index_code", "momentum_score"]).with_columns(
            pl.col("momentum_score").rank(method="ordinal").alias("rank_past"),
        )

        merged = today_ranked.join(past_ranked, on="index_code", how="inner")

        if merged.height < 3:
            return None

        rank_today = merged["rank_today"].to_numpy().astype(float)
        rank_past = merged["rank_past"].to_numpy().astype(float)

        corr = np.corrcoef(rank_today, rank_past)[0, 1]
        if np.isnan(corr):
            return None
        return float(corr)
