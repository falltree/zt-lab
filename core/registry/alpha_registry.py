"""Alpha Registry - 系统大脑，记录每个alpha的完整画像。

存储位置: storage/meta/alpha_registry.parquet

每个Alpha的画像包含:
- 风格分类 (from StyleClassifier)
- 聚类归属 (from AlphaClusterEngine)
- 健康评分 (from AlphaDecayEngine)
- Regime映射 (from RegimeProfiler)
- 行为类型 (behavior analysis)
- 相关性/独立性 (from CorrelationEngine)
"""
from typing import Dict, List, Optional
from datetime import datetime

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("alpha_registry", "trainhub")


# AlphaProfile 字段定义
ALPHA_PROFILE_SCHEMA = {
    "feature": pl.Utf8,
    "style": pl.Utf8,
    "style_confidence": pl.Float64,
    "cluster_id": pl.Int32,
    "is_representative": pl.Boolean,
    "health_score": pl.Float64,
    "decay_level": pl.Utf8,
    "behavior_type": pl.Utf8,
    "turnover": pl.Float64,
    "persistence": pl.Float64,
    "regime_profile": pl.Utf8,  # JSON string
    "best_regime": pl.Utf8,
    "worst_regime": pl.Utf8,
    "independence_score": pl.Float64,
    "half_life_days": pl.Int32,
    "last_updated": pl.Utf8,
}


class AlphaRegistry:
    """Alpha Registry - 系统大脑，记录每个alpha的完整画像。

    存储位置: storage/meta/alpha_registry.parquet
    """

    _instance = None

    def __init__(self) -> None:
        self._profiles: Dict[str, Dict] = {}  # {feature_name: profile_dict}
        self._dirty: bool = False

    @classmethod
    def get_instance(cls) -> "AlphaRegistry":
        """获取单例实例。"""
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load()
        return cls._instance

    def register_profile(self, feature: str, profile: Dict) -> None:
        """注册或更新alpha画像。

        Args:
            feature: 特征名称
            profile: 画像字典，包含AlphaProfile定义的所有字段
        """
        profile["feature"] = feature
        profile["last_updated"] = datetime.now().isoformat()
        self._profiles[feature] = profile
        self._dirty = True
        logger.debug(f"Registered alpha profile: {feature}")

    def get_profile(self, feature: str) -> Optional[Dict]:
        """获取alpha画像。

        Args:
            feature: 特征名称

        Returns:
            画像字典，不存在则返回None
        """
        return self._profiles.get(feature)

    def get_healthy_features(self, min_health: float = 0.3) -> List[str]:
        """获取健康特征列表。

        Args:
            min_health: 最低健康分阈值

        Returns:
            健康特征名称列表
        """
        healthy = []
        for feat, profile in self._profiles.items():
            health_score = profile.get("health_score", 0.0)
            decay_level = profile.get("decay_level", "dead")
            if decay_level == "dead":
                continue
            if health_score >= min_health:
                healthy.append(feat)
        return healthy

    def get_diverse_features(self, max_per_cluster: int = 2) -> List[str]:
        """获取多样性特征列表——每个聚类最多保留max_per_cluster个代表特征。

        优先保留 is_representative=True 的特征，其次按 health_score 降序。

        Args:
            max_per_cluster: 每个聚类最多保留的特征数

        Returns:
            多样性特征名称列表
        """
        # 按cluster_id分组
        cluster_features: Dict[int, List[str]] = {}
        for feat, profile in self._profiles.items():
            cluster_id = profile.get("cluster_id", -1)
            if cluster_id not in cluster_features:
                cluster_features[cluster_id] = []
            cluster_features[cluster_id].append(feat)

        selected = []
        for cluster_id, features in cluster_features.items():
            # 排序: is_representative优先，然后按health_score降序
            sorted_features = sorted(
                features,
                key=lambda f: (
                    self._profiles[f].get("is_representative", False),
                    self._profiles[f].get("health_score", 0.0),
                ),
                reverse=True,
            )
            selected.extend(sorted_features[:max_per_cluster])

        return selected

    def get_regime_best_features(self, regime: str, top_k: int = 10) -> List[str]:
        """获取特定regime下最优特征。

        Args:
            regime: regime名称 (如 "strong_trend", "squeeze" 等)
            top_k: 返回前k个特征

        Returns:
            按regime表现排序的特征名称列表
        """
        scored = []
        for feat, profile in self._profiles.items():
            # 检查best_regime是否匹配
            best_regime = profile.get("best_regime", "")
            regime_profile = profile.get("regime_profile", {})

            # 如果best_regime匹配，给予高分
            if best_regime == regime:
                score = profile.get("health_score", 0.0) * 1.5
            else:
                # 从regime_profile中获取该regime的得分
                score = regime_profile.get(regime, 0.0) if isinstance(regime_profile, dict) else 0.0

            scored.append((feat, score))

        # 按score降序排序
        scored.sort(key=lambda x: x[1], reverse=True)
        return [feat for feat, _ in scored[:top_k]]

    def update_profiles_incremental(self, new_profiles: Dict[str, Dict]) -> int:
        """增量更新画像。仅更新新数据中存在的特征，保留已有画像。

        Args:
            new_profiles: 新的画像字典 {feature_name: profile_dict}

        Returns:
            更新的画像数量
        """
        updated_count = 0
        for feature, profile in new_profiles.items():
            profile["feature"] = feature
            profile["last_updated"] = datetime.now().isoformat()
            self._profiles[feature] = profile
            updated_count += 1

        if updated_count > 0:
            self._dirty = True

        logger.info(
            f"AlphaRegistry incremental: updated {updated_count} profiles, "
            f"total {len(self._profiles)}"
        )
        return updated_count

    def save(self) -> None:
        """保存到 storage/meta/alpha_registry.parquet。"""
        if not self._dirty and len(self._profiles) > 0:
            return

        df = self.to_dataframe()
        if df.is_empty():
            logger.warning("AlphaRegistry: no profiles to save")
            return

        output_path = PathGuard.get_meta_path("alpha_registry.parquet")
        PathGuard.write_parquet(df, output_path)
        self._dirty = False
        logger.info(f"AlphaRegistry: saved {len(self._profiles)} profiles to {output_path}")

    def load(self) -> None:
        """从 storage/meta/alpha_registry.parquet 加载。"""
        registry_path = PathGuard.get_meta_path("alpha_registry.parquet")
        if not PathGuard.exists(registry_path):
            logger.info("AlphaRegistry: no existing registry file, starting fresh")
            return

        try:
            df = PathGuard.read_parquet(registry_path)
            self._profiles = {}

            for row in df.iter_rows(named=True):
                feature = row["feature"]
                profile = dict(row)
                # 解析regime_profile JSON
                if "regime_profile" in profile and isinstance(profile["regime_profile"], str):
                    import json
                    try:
                        profile["regime_profile"] = json.loads(profile["regime_profile"])
                    except (json.JSONDecodeError, TypeError):
                        profile["regime_profile"] = {}
                self._profiles[feature] = profile

            self._dirty = False
            logger.info(f"AlphaRegistry: loaded {len(self._profiles)} profiles")
        except Exception as e:
            logger.warning(f"AlphaRegistry: failed to load registry: {e}")

    def to_dataframe(self) -> pl.DataFrame:
        """导出为DataFrame。

        Returns:
            包含所有alpha画像的Polars DataFrame
        """
        if not self._profiles:
            # 返回空DataFrame，带正确schema
            return pl.DataFrame({
                name: pl.Series([], dtype=dtype)
                for name, dtype in ALPHA_PROFILE_SCHEMA.items()
            })

        rows = []
        for feat, profile in self._profiles.items():
            row = {}
            for field_name in ALPHA_PROFILE_SCHEMA:
                if field_name == "regime_profile" and isinstance(profile.get("regime_profile"), dict):
                    import json
                    row[field_name] = json.dumps(profile.get("regime_profile", {}))
                elif field_name == "feature":
                    row[field_name] = feat
                else:
                    row[field_name] = profile.get(field_name, None)
            rows.append(row)

        return pl.DataFrame(rows)

    def __len__(self) -> int:
        return len(self._profiles)

    def __contains__(self, feature: str) -> bool:
        return feature in self._profiles
