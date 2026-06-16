"""
Logger - 日志系统
统一日志管理
"""
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional
from .path_guard import PathGuard


class Logger:
    """
    日志管理器
    """
    
    _loggers: dict[str, logging.Logger] = {}
    
    @classmethod
    def get_logger(cls, name: str, subdir: str = "datahub") -> logging.Logger:
        """
        获取日志记录器
        
        Args:
            name: 日志名称
            subdir: 日志子目录
            
        Returns:
            Logger对象
        """
        if name in cls._loggers:
            return cls._loggers[name]
        
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)
        
        if not logger.handlers:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            
            # 文件处理器
            log_path = PathGuard.get_log_path(subdir)
            PathGuard.ensure_dir(log_path)
            log_file = log_path / f"{name}_{datetime.now().strftime('%Y%m%d')}.log"
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            
            # 控制台处理器
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        
        cls._loggers[name] = logger
        return logger
