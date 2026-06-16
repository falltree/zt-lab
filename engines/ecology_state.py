"""Ecology State Cache - 缓存ecology分析结果，避免重复计算。

存储位置: storage/meta/ecology_state.parquet

缓存内容:
- 上次分析的日期范围
- 上次分析的feature列表
- 上次的health/cluster/style摘要
- 上次的crowding/exposure/entropy结果
"""
import json
from datetime import datetime
from typing import Dict, List, Optional

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("ecology_state", "trainhub")


class EcologyStateCache:
    """缓存ecology分析结果，支持增量更新判断。"""

    _CACHE_PATH = "storage/meta/ecology_state.parquet"

    @classmethod
    def get_cache_path(cls):
        return PathGuard.get_project_root() / cls._CACHE_PATH

    @classmethod
    def load(cls) -> Optional[Dict]:
        """加载缓存状态。"""
        cache_path = cls.get_cache_path()
        if not PathGuard.exists(cache_path):
            return None
        try:
            df = PathGuard.read_parquet(cache_path)
            if df.is_empty():
                return None
            row = df.row(0, named=True)
            # Parse JSON fields
            for key in ["features", "health_summary", "cluster_summary"]:
                if key in row and isinstance(row[key], str):
                    try:
                        row[key] = json.loads(row[key])
                    except (json.JSONDecodeError, TypeError):
                        row[key] = {}
            return row
        except Exception as e:
            logger.warning(f"Failed to load ecology state cache: {e}")
            return None

    @classmethod
    def save(cls, state: Dict) -> None:
        """保存缓存状态。"""
        cache_path = cls.get_cache_path()
        PathGuard.ensure_dir(cache_path.parent)

        # Convert complex types to JSON strings
        row = dict(state)
        row["last_updated"] = datetime.now().isoformat()
        for key in ["features", "health_summary", "cluster_summary"]:
            if key in row and not isinstance(row[key], str):
                row[key] = json.dumps(row[key], default=str)

        df = pl.DataFrame([row])
        PathGuard.write_parquet(df, cache_path)
        logger.debug(f"Ecology state cache saved: {cache_path}")

    @classmethod
    def needs_update(cls, current_ic_date_range: tuple = None, current_features: List[str] = None) -> bool:
        """判断是否需要重新运行ecology分析。

        条件:
        1. 缓存不存在 → 需要更新
        2. IC日期范围变化 → 需要更新
        3. Feature列表变化超过20% → 需要更新
        4. 缓存超过7天 → 需要更新
        """
        state = cls.load()
        if state is None:
            return True

        # Check age
        last_updated = state.get("last_updated", "")
        if last_updated:
            try:
                last_dt = datetime.fromisoformat(last_updated)
                age_days = (datetime.now() - last_dt).days
                if age_days > 7:
                    logger.info(f"Ecology state cache is {age_days} days old, needs update")
                    return True
            except (ValueError, TypeError):
                return True

        # Check date range
        if current_ic_date_range:
            cached_range = state.get("ic_date_range", "")
            if cached_range:
                try:
                    cached = json.loads(cached_range) if isinstance(cached_range, str) else cached_range
                    if tuple(cached) != current_ic_date_range:
                        return True
                except (json.JSONDecodeError, TypeError):
                    return True

        # Check feature list
        if current_features:
            cached_features = state.get("features", [])
            if isinstance(cached_features, str):
                try:
                    cached_features = json.loads(cached_features)
                except (json.JSONDecodeError, TypeError):
                    cached_features = []
            if cached_features:
                current_set = set(current_features)
                cached_set = set(cached_features)
                diff_ratio = len(current_set.symmetric_difference(cached_set)) / max(len(current_set), 1)
                if diff_ratio > 0.2:
                    logger.info(f"Feature list changed {diff_ratio:.0%}, needs update")
                    return True

        return False

    @classmethod
    def save_after_analysis(cls, results: Dict, ic_date_range: tuple = None) -> None:
        """分析完成后保存缓存。"""
        health_profiles = results.get("health_profiles", {})
        cluster_reports = results.get("cluster_reports", {})

        health_summary = {
            "n_healthy": sum(1 for p in health_profiles.values() if p.get("health_level") == "healthy"),
            "n_warning": sum(1 for p in health_profiles.values() if p.get("health_level") == "warning"),
            "n_decaying": sum(1 for p in health_profiles.values() if p.get("health_level") == "decaying"),
            "n_dead": sum(1 for p in health_profiles.values() if p.get("health_level") == "dead"),
        }

        cluster_summary = {
            "n_clusters": len(cluster_reports),
        }

        features = list(results.get("decay_reports", {}).keys())

        state = {
            "ic_date_range": list(ic_date_range) if ic_date_range else [],
            "features": features,
            "n_features": len(features),
            "health_summary": health_summary,
            "cluster_summary": cluster_summary,
        }

        cls.save(state)
