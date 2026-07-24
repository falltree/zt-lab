from typing import Dict, Type, Optional, List
from core.logger import Logger

logger = Logger.get_logger("pipeline_registry", "trainhub")

_PIPELINE_REGISTRY: Dict[str, dict] = {}


def register_pipeline(
    name: str,
    pipeline_cls: Type,
    layer: str,
    description: str = "",
):
    if name in _PIPELINE_REGISTRY:
        logger.warning(f"Pipeline '{name}' already registered, overwriting")
    _PIPELINE_REGISTRY[name] = {
        "class": pipeline_cls,
        "layer": layer,
        "description": description,
    }
    logger.debug(f"Registered pipeline: {name} (layer={layer})")


def get_pipeline(name: str) -> Optional[object]:
    entry = _PIPELINE_REGISTRY.get(name)
    if entry is None:
        logger.error(f"Pipeline '{name}' not found. Available: {list(_PIPELINE_REGISTRY.keys())}")
        return None
    return entry["class"]()


def list_pipelines(layer: Optional[str] = None) -> List[dict]:
    results = []
    for name, entry in _PIPELINE_REGISTRY.items():
        if layer is None or entry["layer"] == layer:
            results.append({
                "name": name,
                "layer": entry["layer"],
                "description": entry["description"],
                "class": entry["class"].__name__,
            })
    return results


class PipelineRegistry:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def register(cls, name: str, layer: str, description: str = ""):
        def decorator(pipeline_cls):
            register_pipeline(name, pipeline_cls, layer, description)
            return pipeline_cls
        return decorator

    @classmethod
    def get(cls, name: str):
        return get_pipeline(name)

    @classmethod
    def list(cls, layer: Optional[str] = None):
        return list_pipelines(layer)

    @classmethod
    def auto_discover(cls):
        import importlib
        pipeline_modules = [
            "trainer.pipelines.train_fast",
            "trainer.pipelines.train_default",
            "trainer.pipelines.train_strict",
            "trainer.pipelines.train_production_v2",
            "trainer.pipelines.train_incremental",
            "trainer.pipelines.validate_walkforward",
            "trainer.pipelines.predict_latest",
            "trainer.pipelines.research_feature",
            "trainer.pipelines.production_daily",
            "trainer.pipelines.mature_labels",
        ]
        for mod_path in pipeline_modules:
            try:
                importlib.import_module(mod_path)
            except ImportError as e:
                logger.debug(f"Pipeline module not available: {mod_path} ({e})")
