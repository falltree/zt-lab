"""
Scheduler - 定时调度
简单的定时任务调度
"""
import time
from typing import Callable, Optional
from datetime import datetime
from .logger import Logger


class Scheduler:
    """
    调度器
    """
    
    _tasks: list[dict] = []
    
    @classmethod
    def add_task(cls, name: str, callback: Callable, interval_seconds: int, 
                 run_now: bool = False) -> None:
        """
        添加定时任务
        
        Args:
            name: 任务名称
            callback: 回调函数
            interval_seconds: 间隔秒数
            run_now: 是否立即运行
        """
        cls._tasks.append({
            "name": name,
            "callback": callback,
            "interval": interval_seconds,
            "last_run": None
        })
        
        if run_now:
            callback()
    
    @classmethod
    def run(cls, stop_event: Optional[any] = None) -> None:
        """
        运行调度器
        
        Args:
            stop_event: 停止事件
        """
        logger = Logger.get_logger("scheduler", "datahub")
        logger.info("Scheduler started")
        
        while True:
            if stop_event and stop_event.is_set():
                break
            
            now = time.time()
            
            for task in cls._tasks:
                last_run = task["last_run"]
                if last_run is None or now - last_run >= task["interval"]:
                    try:
                        logger.info(f"Running task: {task['name']}")
                        task["callback"]()
                        task["last_run"] = now
                    except Exception as e:
                        logger.error(f"Task error {task['name']}: {e}")
            
            time.sleep(1)
