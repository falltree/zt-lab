"""
State Manager - 状态管理
管理系统运行状态
"""
import json
from datetime import datetime
from typing import Any, Optional
from .path_guard import PathGuard


class StateManager:
    """
    状态管理器
    """
    
    _state: dict[str, Any] = {}
    _state_file = "system_state.json"
    
    @classmethod
    def load(cls) -> None:
        """加载状态"""
        state_path = PathGuard.get_meta_path(cls._state_file)
        if PathGuard.exists(state_path):
            with open(state_path, 'r', encoding='utf-8') as f:
                cls._state = json.load(f)
    
    @classmethod
    def save(cls) -> None:
        """保存状态（合并文件中已有的状态，避免覆盖其他模块设置的状态）"""
        state_path = PathGuard.get_meta_path(cls._state_file)
        PathGuard.ensure_dir(state_path.parent)
        
        existing = {}
        if PathGuard.exists(state_path):
            with open(state_path, 'r', encoding='utf-8') as f:
                existing = json.load(f)
        
        existing.update(cls._state)
        
        with open(state_path, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def get(cls, key: str, default: Any = None) -> Any:
        """获取状态"""
        return cls._state.get(key, default)
    
    @classmethod
    def set(cls, key: str, value: Any) -> None:
        """设置状态"""
        cls._state[key] = value
        cls._state[f"{key}_updated_at"] = datetime.now().isoformat()
    
    @classmethod
    def set_last_update(cls, data_type: str, date: str) -> None:
        """设置最后更新日期"""
        cls.set(f"last_update_{data_type}", date)
    
    @classmethod
    def get_last_update(cls, data_type: str) -> Optional[str]:
        """获取最后更新日期"""
        return cls.get(f"last_update_{data_type}")
