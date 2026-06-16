"""
Execution Guard - 执行上下文
限制模块权限，防止AI乱写
"""
from contextlib import contextmanager
from typing import Optional
from .logger import Logger


class ExecutionGuard:
    """
    执行守护者
    限制模块权限
    """
    
    _current_module: Optional[str] = None
    _allowed_write_paths: dict[str, list[str]] = {
        "raw_engine": ["storage/raw", "logs/datahub"],
        "factor_engine": ["storage/factors", "logs/datahub"],
        "cs_engine": ["storage/cs", "logs/datahub"],
        "trainer": ["storage/models", "storage/backtest", "logs/trainhub"],
        "predictor": ["storage/predictions", "logs/predict"],
        "universe_engine": ["storage/meta", "logs/datahub"],
    }
    
    @classmethod
    @contextmanager
    def enter(cls, module_name: str):
        """
        进入模块执行上下文
        
        Args:
            module_name: 模块名称
        """
        old_module = cls._current_module
        cls._current_module = module_name
        
        logger = Logger.get_logger(module_name, "datahub" if "engine" in module_name else "trainhub")
        logger.info(f"Entering module: {module_name}")
        
        try:
            yield
        finally:
            logger.info(f"Exiting module: {module_name}")
            cls._current_module = old_module
    
    @classmethod
    def get_current_module(cls) -> Optional[str]:
        """获取当前模块"""
        return cls._current_module
    
    @classmethod
    def is_allowed_write(cls, path: str) -> bool:
        """
        检查是否允许写入路径
        
        Args:
            path: 路径
            
        Returns:
            是否允许
        """
        if cls._current_module is None:
            return True
        
        allowed_paths = cls._allowed_write_paths.get(cls._current_module, [])
        return any(allowed in path for allowed in allowed_paths)
