from trainer.registry.pipeline_registry import PipelineRegistry

PipelineRegistry.auto_discover()

__all__ = ["PipelineRegistry"]
