"""
Version Guard - 模块版本保护
防止正确模块被覆盖
"""
from datetime import datetime
from typing import Optional
from .path_guard import PathGuard
from .logger import Logger


class VersionGuard:
    """
    版本守护者
    """
    
    _versions: dict[str, str] = {}
    
    @classmethod
    def register(cls, module_name: str, version: str) -> None:
        """注册模块版本"""
        cls._versions[module_name] = version
    
    @classmethod
    def get(cls, module_name: str) -> Optional[str]:
        """获取模块版本"""
        return cls._versions.get(module_name)
    
    @classmethod
    def check_update(cls, module_name: str, new_version: str) -> bool:
        """
        检查是否允许更新
        
        Args:
            module_name: 模块名称
            new_version: 新版本
            
        Returns:
            是否允许
        """
        old_version = cls.get(module_name)
        if old_version and old_version >= new_version:
            logger = Logger.get_logger("version_guard", "errors")
            logger.warning(f"Version downgrade detected: {old_version} -> {new_version}")
            return False
        return True
