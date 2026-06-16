"""
Model Registry — V2增强版
模型版本管理、训练指标记录、回滚机制。

核心功能:
  - 模型版本号自动递增
  - 训练指标记录（IC/ICIR/Sharpe/MaxDD等）
  - 模型回滚到指定版本
  - 模型promotion（candidate → production）
"""
import json
from datetime import datetime
from typing import Dict, Optional, List
from pathlib import Path

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("model_registry", "trainhub")

_MODEL_REGISTRY: Dict[str, dict] = {}

REGISTRY_ROOT = PathGuard.get_project_root() / "storage" / "models" / "registry"


def register_model(
    name: str,
    model_type: str,
    description: str = "",
    default_params: Optional[dict] = None,
):
    _MODEL_REGISTRY[name] = {
        "name": name,
        "type": model_type,
        "description": description,
        "default_params": default_params or {},
    }


def get_model_config(name: str) -> Optional[dict]:
    return _MODEL_REGISTRY.get(name)


def list_models(model_type: Optional[str] = None) -> Dict[str, dict]:
    if model_type is None:
        return dict(_MODEL_REGISTRY)
    return {k: v for k, v in _MODEL_REGISTRY.items() if v["type"] == model_type}


class ModelRegistry:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ================================================================
    # 基础配置注册（V1兼容）
    # ================================================================
    @classmethod
    def register(cls, name: str, model_type: str, **kwargs):
        register_model(name, model_type, **kwargs)

    @classmethod
    def get(cls, name: str) -> Optional[dict]:
        return get_model_config(name)

    @classmethod
    def list(cls, model_type: Optional[str] = None):
        return list_models(model_type)

    @classmethod
    def load_from_config(cls):
        from core.config_loader import ConfigLoader
        try:
            train_cfg = ConfigLoader.load("train")
            if train_cfg and "lgbm" in train_cfg:
                register_model(
                    name="lgb_ranker",
                    model_type="lambdarank",
                    description="LightGBM LambdaRank for cross-sectional ranking",
                    default_params=train_cfg["lgbm"],
                )
            register_model(
                name="daily_model",
                model_type="lambdarank",
                description="Daily long-term structural model",
                default_params=train_cfg.get("lgbm", {}) if train_cfg else {},
            )
            register_model(
                name="hybrid_model",
                model_type="lambdarank",
                description="Hybrid short-term model (daily + min60 features)",
                default_params=train_cfg.get("lgbm", {}) if train_cfg else {},
            )
            logger.info(f"Registered {len(_MODEL_REGISTRY)} model configs")
        except Exception as e:
            logger.warning(f"Failed to load model config: {e}")

    @classmethod
    def get_production_model_path(cls, model_name: str):
        filename = f"{model_name}.txt"
        return PathGuard.get_model_path("production", filename)

    # ================================================================
    # V2: 版本管理 + 训练指标
    # ================================================================
    @classmethod
    def _ensure_registry_dir(cls):
        PathGuard.ensure_dir(REGISTRY_ROOT)

    @classmethod
    def record_model_version(cls, model_name: str, metrics: Dict,
                             feature_version: str = None,
                             train_window: Dict = None,
                             hyperparams: Dict = None) -> str:
        """
        记录模型版本。每次训练后调用。
        返回版本号，如 "daily_model_v3"。
        """
        cls._ensure_registry_dir()

        # 读取现有版本历史
        history = cls._load_version_history(model_name)
        next_version = len(history) + 1
        version_id = f"{model_name}_v{next_version}"

        record = {
            "version_id": version_id,
            "model_name": model_name,
            "version": next_version,
            "created_at": datetime.now().isoformat(),
            "feature_version": feature_version or "unknown",
            "train_window": train_window or {},
            "hyperparams": hyperparams or {},
            "metrics": metrics,
            "status": "candidate",  # candidate → production → deprecated
        }

        history.append(record)
        cls._save_version_history(model_name, history)

        logger.info(f"  Model version recorded: {version_id}")
        logger.info(f"    IC={metrics.get('ic', 'N/A')}, ICIR={metrics.get('icir', 'N/A')}")
        return version_id

    @classmethod
    def promote_to_production(cls, model_name: str, version: int = None) -> bool:
        """
        将指定版本提升为生产版本。
        如果不指定version，提升最新的candidate版本。
        """
        history = cls._load_version_history(model_name)
        if not history:
            logger.error(f"No version history for {model_name}")
            return False

        # 将所有现有production版本降级为deprecated
        for record in history:
            if record["status"] == "production":
                record["status"] = "deprecated"

        # 提升目标版本
        target = None
        if version is not None:
            for record in history:
                if record["version"] == version:
                    target = record
                    break
        else:
            # 找最新的candidate
            for record in reversed(history):
                if record["status"] == "candidate":
                    target = record
                    break

        if target is None:
            logger.error(f"No candidate version found for {model_name}")
            return False

        target["status"] = "production"
        target["promoted_at"] = datetime.now().isoformat()
        cls._save_version_history(model_name, history)

        logger.info(f"  Model {model_name} v{target['version']} promoted to production")
        return True

    @classmethod
    def get_production_version(cls, model_name: str) -> Optional[Dict]:
        """获取当前生产版本信息。"""
        history = cls._load_version_history(model_name)
        for record in reversed(history):
            if record["status"] == "production":
                return record
        return None

    @classmethod
    def get_version_history(cls, model_name: str) -> List[Dict]:
        """获取模型版本历史。"""
        return cls._load_version_history(model_name)

    @classmethod
    def rollback(cls, model_name: str, version: int) -> bool:
        """回滚到指定版本（将其设为production）。"""
        return cls.promote_to_production(model_name, version)

    @classmethod
    def _load_version_history(cls, model_name: str) -> List[Dict]:
        history_path = REGISTRY_ROOT / f"{model_name}_history.json"
        if not history_path.exists():
            return []
        try:
            return json.loads(PathGuard.read_bytes(history_path).decode("utf-8"))
        except Exception:
            return []

    @classmethod
    def _save_version_history(cls, model_name: str, history: List[Dict]):
        history_path = REGISTRY_ROOT / f"{model_name}_history.json"
        cls._ensure_registry_dir()
        PathGuard.write_bytes(
            history_path,
            json.dumps(history, indent=2, ensure_ascii=False).encode("utf-8")
        )

    # ================================================================
    # V2: 模型比较与选择
    # ================================================================
    @classmethod
    def compare_versions(cls, model_name: str) -> Optional[pl.DataFrame]:
        """比较模型所有版本的指标。"""
        history = cls._load_version_history(model_name)
        if not history:
            return None

        rows = []
        for record in history:
            row = {
                "version": record["version"],
                "version_id": record["version_id"],
                "status": record["status"],
                "created_at": record.get("created_at", ""),
                "feature_version": record.get("feature_version", ""),
            }
            row.update(record.get("metrics", {}))
            rows.append(row)

        return pl.DataFrame(rows)
