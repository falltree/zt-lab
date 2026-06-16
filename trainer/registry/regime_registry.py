from typing import Dict, Optional
from core.logger import Logger

logger = Logger.get_logger("regime_registry", "trainhub")

_REGIME_REGISTRY: Dict[str, dict] = {}


def register_regime(
    name: str,
    method: str,
    description: str = "",
    params: Optional[dict] = None,
):
    _REGIME_REGISTRY[name] = {
        "name": name,
        "method": method,
        "description": description,
        "params": params or {},
    }


def get_regime_config(name: str) -> Optional[dict]:
    return _REGIME_REGISTRY.get(name)


class RegimeRegistry:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def register(cls, name: str, method: str, **kwargs):
        register_regime(name, method, **kwargs)

    @classmethod
    def get(cls, name: str) -> Optional[dict]:
        return get_regime_config(name)

    @classmethod
    def load_from_config(cls):
        from core.config_loader import ConfigLoader
        try:
            train_cfg = ConfigLoader.load("train")
            regime_cfg = train_cfg.get("regime", {}) if train_cfg else {}
            register_regime(
                name="ma_cross_vol",
                method="ma_cross_trend",
                description="Market proxy index MA cross (5/20/60) + vol percentile",
                params={
                    "ma_short": regime_cfg.get("ma_short", 5),
                    "ma_mid": regime_cfg.get("ma_mid", 20),
                    "ma_long": regime_cfg.get("ma_long", 60),
                    "vol_window": regime_cfg.get("vol_window", 20),
                    "vol_percentile_high": regime_cfg.get("vol_percentile_high", 0.6),
                },
            )
            logger.info(f"Registered {len(_REGIME_REGISTRY)} regime configs")
        except Exception as e:
            logger.warning(f"Failed to load regime config: {e}")
