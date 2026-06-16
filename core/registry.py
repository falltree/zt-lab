"""
Registry - 模块注册中心
所有正式模块必须在此注册
"""
from typing import Dict, Any, Callable, Optional
from dataclasses import dataclass


@dataclass
class ModuleInfo:
    """模块信息"""
    name: str
    version: str
    description: str
    module_type: str
    callback: Optional[Callable] = None


class Registry:
    """
    模块注册中心
    """
    
    _raw_engines: Dict[str, ModuleInfo] = {}
    _factor_engines: Dict[str, ModuleInfo] = {}
    _train_modes: Dict[str, ModuleInfo] = {}
    _predict_modes: Dict[str, ModuleInfo] = {}
    _factor_families: Dict[str, ModuleInfo] = {}
    _factors: Dict[str, ModuleInfo] = {}
    
    @classmethod
    def register_raw_engine(cls, name: str, version: str, description: str, callback: Callable = None) -> None:
        """注册原始数据引擎"""
        cls._raw_engines[name] = ModuleInfo(name, version, description, "raw_engine", callback)
    
    @classmethod
    def register_factor_engine(cls, name: str, version: str, description: str, callback: Callable = None) -> None:
        """注册因子引擎"""
        cls._factor_engines[name] = ModuleInfo(name, version, description, "factor_engine", callback)
    
    @classmethod
    def register_train_mode(cls, name: str, version: str, description: str, callback: Callable = None) -> None:
        """注册训练模式"""
        cls._train_modes[name] = ModuleInfo(name, version, description, "train_mode", callback)
    
    @classmethod
    def register_predict_mode(cls, name: str, version: str, description: str, callback: Callable = None) -> None:
        """注册预测模式"""
        cls._predict_modes[name] = ModuleInfo(name, version, description, "predict_mode", callback)
    
    @classmethod
    def register_factor_family(cls, name: str, version: str, description: str, callback: Callable = None) -> None:
        """注册因子族"""
        cls._factor_families[name] = ModuleInfo(name, version, description, "factor_family", callback)
    
    @classmethod
    def register_factor(cls, name: str, version: str, description: str, callback: Callable = None) -> None:
        """注册因子"""
        cls._factors[name] = ModuleInfo(name, version, description, "factor", callback)
    
    @classmethod
    def get_raw_engine(cls, name: str) -> Optional[ModuleInfo]:
        """获取原始数据引擎"""
        return cls._raw_engines.get(name)
    
    @classmethod
    def get_factor_engine(cls, name: str) -> Optional[ModuleInfo]:
        """获取因子引擎"""
        return cls._factor_engines.get(name)
    
    @classmethod
    def get_train_mode(cls, name: str) -> Optional[ModuleInfo]:
        """获取训练模式"""
        return cls._train_modes.get(name)
    
    @classmethod
    def get_predict_mode(cls, name: str) -> Optional[ModuleInfo]:
        """获取预测模式"""
        return cls._predict_modes.get(name)
    
    @classmethod
    def list_raw_engines(cls) -> list[str]:
        """列出所有原始数据引擎"""
        return list(cls._raw_engines.keys())
    
    @classmethod
    def list_factor_engines(cls) -> list[str]:
        """列出所有因子引擎"""
        return list(cls._factor_engines.keys())
    
    @classmethod
    def list_train_modes(cls) -> list[str]:
        """列出所有训练模式"""
        return list(cls._train_modes.keys())
    
    @classmethod
    def list_predict_modes(cls) -> list[str]:
        """列出所有预测模式"""
        return list(cls._predict_modes.keys())
    
    @classmethod
    def list_factor_families(cls) -> list[str]:
        """列出所有因子族"""
        return list(cls._factor_families.keys())
    
    @classmethod
    def list_factors(cls) -> list[str]:
        """列出所有因子"""
        return list(cls._factors.keys())
