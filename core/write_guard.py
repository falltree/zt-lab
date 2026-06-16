"""
Write Guard - 文件写入保护
防止误写操作
"""
from .path_guard import PathGuard
from .execution_guard import ExecutionGuard
from .logger import Logger


class WriteGuard:
    """
    写入守护者
    """
    
    @classmethod
    def check_write(cls, path: str) -> bool:
        """
        检查写入权限
        
        Args:
            path: 路径
            
        Returns:
            是否允许
        """
        if not ExecutionGuard.is_allowed_write(path):
            logger = Logger.get_logger("write_guard", "errors")
            logger.warning(f"Write access denied: {path}")
            return False
        return True
