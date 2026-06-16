"""
Sanitizer - 自动清理器
清理临时文件和旧日志
"""
from datetime import datetime, timedelta
from pathlib import Path
from .path_guard import PathGuard
from .logger import Logger


class Sanitizer:
    """
    清理器
    """
    
    @classmethod
    def cleanup_old_logs(cls, days: int = 30) -> None:
        """
        清理旧日志
        
        Args:
            days: 保留天数
        """
        logger = Logger.get_logger("sanitizer", "datahub")
        cutoff = datetime.now() - timedelta(days=days)
        
        for subdir in ["datahub", "trainhub", "update", "rebuild", "predict", "errors"]:
            log_path = PathGuard.get_log_path(subdir)
            if not PathGuard.exists(log_path):
                continue
            
            for log_file in log_path.glob("*.log"):
                mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
                if mtime < cutoff:
                    log_file.unlink()
                    logger.info(f"Removed old log: {log_file}")
    
    @classmethod
    def cleanup_sandbox(cls) -> None:
        """清理沙盒临时文件"""
        logger = Logger.get_logger("sanitizer", "datahub")
        
        temp_path = PathGuard.get_sandbox_path("temp_output")
        if PathGuard.exists(temp_path):
            for item in temp_path.iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    import shutil
                    shutil.rmtree(item)
            logger.info("Cleaned sandbox temp_output")
    
    @classmethod
    def cleanup_cache(cls, days: int = 7) -> None:
        """
        清理缓存
        
        Args:
            days: 保留天数
        """
        logger = Logger.get_logger("sanitizer", "datahub")
        cutoff = datetime.now() - timedelta(days=days)
        
        cache_path = PathGuard.get_cache_path()
        if not PathGuard.exists(cache_path):
            return
        
        for cache_file in cache_path.glob("*"):
            mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
            if mtime < cutoff:
                if cache_file.is_file():
                    cache_file.unlink()
                elif cache_file.is_dir():
                    import shutil
                    shutil.rmtree(cache_file)
                logger.info(f"Removed cache: {cache_file}")
