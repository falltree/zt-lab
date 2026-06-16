"""
Pipeline Guard - 流程保护
强制执行顺序
"""
from typing import List
from .state_manager import StateManager
from .logger import Logger


class PipelineGuard:
    """
    流程守护者
    """
    
    # 定义管道顺序
    _pipeline_order = {
        "update": ["raw", "factor", "cs"],
        "train": ["cs", "alpha", "train", "predict"],
    }
    
    @classmethod
    def check_order(cls, pipeline: str, step: str) -> bool:
        """
        检查执行顺序
        
        Args:
            pipeline: 管道名称
            step: 当前步骤
            
        Returns:
            是否允许
        """
        order = cls._pipeline_order.get(pipeline, [])
        if step not in order:
            return True
        
        step_index = order.index(step)
        for prev_step in order[:step_index]:
            last_update = StateManager.get_last_update(prev_step)
            if not last_update:
                logger = Logger.get_logger("pipeline_guard", "errors")
                logger.error(f"Pipeline order violation: {prev_step} must run before {step}")
                return False
        
        return True
