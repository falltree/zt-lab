from typing import Dict, Optional
from core.logger import Logger

logger = Logger.get_logger("validation_registry", "trainhub")

_VALIDATION_REGISTRY: Dict[str, dict] = {}


def register_validation(
    name: str,
    vtype: str,
    description: str = "",
    params: Optional[dict] = None,
):
    _VALIDATION_REGISTRY[name] = {
        "name": name,
        "type": vtype,
        "description": description,
        "params": params or {},
    }


def get_validation_config(name: str) -> Optional[dict]:
    return _VALIDATION_REGISTRY.get(name)


class ValidationRegistry:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def register(cls, name: str, vtype: str, **kwargs):
        register_validation(name, vtype, **kwargs)

    @classmethod
    def get(cls, name: str) -> Optional[dict]:
        return get_validation_config(name)

    @classmethod
    def load_from_config(cls):
        from core.config_loader import ConfigLoader
        try:
            train_cfg = ConfigLoader.load("train")
            wf_cfg = train_cfg.get("walkforward", {}) if train_cfg else {}
            register_validation(
                name="walkforward",
                vtype="rolling",
                description="Rolling WalkForward validation with time decay",
                params={
                    "train_months": wf_cfg.get("train_months", 18),
                    "test_months": wf_cfg.get("test_months", 3),
                    "step_months": wf_cfg.get("step_months", 1),
                    "time_decay_halflife": wf_cfg.get("time_decay_halflife", 90),
                    "time_decay_floor": wf_cfg.get("time_decay_floor", 0.2),
                },
            )
            register_validation(
                name="leakage_check",
                vtype="static",
                description="Feature leakage detection",
                params={},
            )
            register_validation(
                name="regime_balanced",
                vtype="cross_section",
                description="Regime-balanced validation ensuring all regimes represented",
                params={},
            )
            logger.info(f"Registered {len(_VALIDATION_REGISTRY)} validation configs")
        except Exception as e:
            logger.warning(f"Failed to load validation config: {e}")
