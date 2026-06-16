"""
Config Loader - 配置读取
统一配置管理
"""
import yaml
from typing import Any, Dict
from .path_guard import PathGuard


class ConfigLoader:
    """
    配置加载器
    """
    
    _configs: Dict[str, Dict[str, Any]] = {}
    
    @classmethod
    def load(cls, config_name: str) -> Dict[str, Any]:
        """
        加载配置
        
        Args:
            config_name: 配置名称 (不含扩展名)
            
        Returns:
            配置字典
        """
        if config_name in cls._configs:
            return cls._configs[config_name]
        
        config_path = PathGuard.get_config_path(f"{config_name}.yaml")
        if PathGuard.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                cls._configs[config_name] = config or {}
                return cls._configs[config_name]
        
        return {}
    
    @classmethod
    def get(cls, config_name: str, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            config_name: 配置名称
            key: 配置键
            default: 默认值
            
        Returns:
            配置值
        """
        config = cls.load(config_name)
        return config.get(key, default)
    
    @classmethod
    def reload(cls, config_name: str) -> Dict[str, Any]:
        """
        重新加载配置
        
        Args:
            config_name: 配置名称
            
        Returns:
            配置字典
        """
        if config_name in cls._configs:
            del cls._configs[config_name]
        return cls.load(config_name)
