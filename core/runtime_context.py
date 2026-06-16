"""
Runtime Context - 运行时上下文
全局运行时上下文
"""
from typing import Any, Dict


class RuntimeContext:
    """
    运行时上下文
    """
    
    _context: Dict[str, Any] = {}
    
    @classmethod
    def set(cls, key: str, value: Any) -> None:
        """设置上下文"""
        cls._context[key] = value
    
    @classmethod
    def get(cls, key: str, default: Any = None) -> Any:
        """获取上下文"""
        return cls._context.get(key, default)
    
    @classmethod
    def clear(cls) -> None:
        """清空上下文"""
        cls._context.clear()
    
    @classmethod
    def all(cls) -> Dict[str, Any]:
        """获取所有上下文"""
        return cls._context.copy()
