from typing import Dict, List, Optional
from core.logger import Logger

logger = Logger.get_logger("feature_registry", "trainhub")

_FEATURE_REGISTRY: Dict[str, dict] = {}


def register_feature_group(
    name: str,
    family: str,
    features: List[str],
    available_since: str = "2014-01-01",
    coverage_ratio: float = 1.0,
    validated: bool = False,
    locked: bool = False,
):
    _FEATURE_REGISTRY[name] = {
        "name": name,
        "family": family,
        "features": features,
        "available_since": available_since,
        "coverage_ratio": coverage_ratio,
        "validated": validated,
        "locked": locked,
    }


def get_feature_groups(family: Optional[str] = None, validated_only: bool = True) -> Dict[str, dict]:
    results = {}
    for name, entry in _FEATURE_REGISTRY.items():
        if family is not None and entry["family"] != family:
            continue
        if validated_only and not (entry["validated"] and entry["locked"]):
            continue
        results[name] = entry
    return results


def get_all_production_features() -> List[str]:
    features = []
    for entry in _FEATURE_REGISTRY.values():
        if entry["validated"] and entry["locked"]:
            features.extend(entry["features"])
    return features


class FeatureRegistry:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def register(cls, name: str, family: str, features: List[str], **kwargs):
        register_feature_group(name, family, features, **kwargs)

    @classmethod
    def get_production_features(cls) -> List[str]:
        return get_all_production_features()

    @classmethod
    def get_groups(cls, family: Optional[str] = None, validated_only: bool = True) -> Dict[str, dict]:
        return get_feature_groups(family, validated_only)

    @classmethod
    def load_from_config(cls):
        from core.config_loader import ConfigLoader
        try:
            factors_cfg = ConfigLoader.load("factors")
            if factors_cfg and "groups" in factors_cfg:
                for group_name, group_data in factors_cfg["groups"].items():
                    register_feature_group(
                        name=group_name,
                        family=group_data.get("family", "unknown"),
                        features=group_data.get("features", []),
                        available_since=group_data.get("available_since", "2014-01-01"),
                        coverage_ratio=group_data.get("coverage_ratio", 1.0),
                        validated=group_data.get("validated", False),
                        locked=group_data.get("locked", False),
                    )
                logger.info(f"Loaded {len(factors_cfg['groups'])} feature groups from config")
        except Exception as e:
            logger.warning(f"Failed to load feature config: {e}")
