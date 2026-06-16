"""
Alpha Registry - Alpha注册中心
管理所有Alpha因子
"""
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, asdict

from core.logger import Logger

logger = Logger.get_logger("alpha_registry", "datahub")


@dataclass
class AlphaInfo:
    """Alpha因子信息"""
    name: str
    family: str
    description: str
    inputs: List[str]
    created_at: str = ""


class AlphaRegistry:
    """
    Alpha注册中心
    """
    
    _alphas: Dict[str, AlphaInfo] = {}
    _factories: Dict[str, Callable] = {}
    
    @classmethod
    def register(cls, name: str, family: str, description: str, 
                 inputs: List[str], factory: Optional[Callable] = None) -> None:
        """
        注册Alpha因子
        
        Args:
            name: 因子名称
            family: 因子族
            description: 描述
            inputs: 输入列
            factory: 工厂函数
        """
        cls._alphas[name] = AlphaInfo(
            name=name,
            family=family,
            description=description,
            inputs=inputs
        )
        
        if factory:
            cls._factories[name] = factory
        
        logger.info(f"Registered alpha: {name} (family: {family})")
    
    @classmethod
    def get(cls, name: str) -> Optional[AlphaInfo]:
        """获取Alpha信息"""
        return cls._alphas.get(name)
    
    @classmethod
    def get_by_family(cls, family: str) -> List[AlphaInfo]:
        """获取指定家族的所有Alpha"""
        return [a for a in cls._alphas.values() if a.family == family]
    
    @classmethod
    def list_all(cls) -> List[str]:
        """列出所有已注册的Alpha名称"""
        return list(cls._alphas.keys())
    
    @classmethod
    def exists(cls, name: str) -> bool:
        """检查Alpha是否存在"""
        return name in cls._alphas
    
    @classmethod
    def get_factory(cls, name: str) -> Optional[Callable]:
        """获取Alpha工厂函数"""
        return cls._factories.get(name)
    
    @classmethod
    def clear(cls) -> None:
        """清空所有注册"""
        cls._alphas.clear()
        cls._factories.clear()
