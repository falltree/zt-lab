from typing import Dict, Optional
from core.logger import Logger

logger = Logger.get_logger("label_registry", "trainhub")

_LABEL_REGISTRY: Dict[str, dict] = {}


def register_label(
    name: str,
    return_col: str,
    method: str,
    description: str = "",
    params: Optional[dict] = None,
):
    _LABEL_REGISTRY[name] = {
        "name": name,
        "return_col": return_col,
        "method": method,
        "description": description,
        "params": params or {},
    }


def get_label_config(name: str) -> Optional[dict]:
    return _LABEL_REGISTRY.get(name)


class LabelRegistry:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def register(cls, name: str, return_col: str, method: str, **kwargs):
        register_label(name, return_col, method, **kwargs)

    @classmethod
    def get(cls, name: str) -> Optional[dict]:
        return get_label_config(name)

    @classmethod
    def load_defaults(cls):
        register_label(
            name="rank_bin_5d",
            return_col="excess_return_5d",
            method="qcut",
            description="5-day excess return rank bin (IC target == training target)",
            params={"n_bins": 5},
        )
        register_label(
            name="rank_bin_1d",
            return_col="excess_return_1d",
            method="qcut",
            description="1-day excess return rank bin",
            params={"n_bins": 5},
        )
        register_label(
            name="rank_bin_10d",
            return_col="excess_return_10d",
            method="qcut",
            description="10-day excess return rank bin",
            params={"n_bins": 5},
        )
        register_label(
            name="rank_pct_5d",
            return_col="excess_return_5d",
            method="rank_pct",
            description="5-day excess return percentile rank",
            params={},
        )
        logger.info(f"Registered {len(_LABEL_REGISTRY)} label configs")
