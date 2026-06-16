"""
Factor State Manager - 状态型因子引擎核心
负责维护递归因子的连续状态，跨partition无缝计算
"""
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class FactorState:
    """因子状态数据类"""
    symbol: str
    factor_name: str
    date: str
    values: Dict[str, float]
    checksum: str


class FactorStateManager:
    """
    因子状态管理器
    
    核心职责：
    1. 维护每个股票的递归因子状态
    2. 保存/恢复状态，实现跨partition连续计算
    3. 状态校验，防止数据损坏
    """
    
    def __init__(self, state_dir: str = "/home/falltree/zt-lab/storage/meta/factor_states"):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._current_state: Dict[str, Dict[str, Any]] = {}
    
    def _get_state_file(self, symbol: str, factor_name: str) -> Path:
        """获取状态文件路径"""
        return self.state_dir / f"{symbol}_{factor_name}_state.json"
    
    def save_state(
        self, 
        symbol: str, 
        factor_name: str, 
        date: str, 
        values: Dict[str, float],
        checksum: Optional[str] = None
    ) -> bool:
        """
        保存因子状态到磁盘
        
        Args:
            symbol: 股票代码
            factor_name: 因子名称
            date: 当前日期
            values: 因子值字典
            checksum: 校验和（可选）
        
        Returns:
            是否保存成功
        """
        state = FactorState(
            symbol=symbol,
            factor_name=factor_name,
            date=date,
            values=values,
            checksum=checksum or self._compute_checksum(values)
        )
        
        state_file = self._get_state_file(symbol, factor_name)
        
        try:
            with open(state_file, 'w') as f:
                json.dump(asdict(state), f, indent=2)
            
            # 更新内存状态
            key = f"{symbol}_{factor_name}"
            self._current_state[key] = asdict(state)
            
            return True
        except Exception as e:
            print(f"❌ 保存状态失败: {e}")
            return False
    
    def load_state(self, symbol: str, factor_name: str) -> Optional[FactorState]:
        """
        从磁盘加载因子状态
        
        Args:
            symbol: 股票代码
            factor_name: 因子名称
        
        Returns:
            因子状态，如果不存在返回None
        """
        state_file = self._get_state_file(symbol, factor_name)
        
        if not state_file.exists():
            return None
        
        try:
            with open(state_file, 'r') as f:
                data = json.load(f)
            
            state = FactorState(**data)
            
            # 更新内存状态
            key = f"{symbol}_{factor_name}"
            self._current_state[key] = data
            
            return state
        except Exception as e:
            print(f"❌ 加载状态失败: {e}")
            return None
    
    def get_latest_state(self, symbol: str, factor_name: str) -> Optional[FactorState]:
        """
        获取最新的因子状态（从内存或磁盘）
        """
        key = f"{symbol}_{factor_name}"
        
        if key in self._current_state:
            return FactorState(**self._current_state[key])
        
        return self.load_state(symbol, factor_name)
    
    def _compute_checksum(self, values: Dict[str, float]) -> str:
        """计算状态校验和"""
        import hashlib
        data_str = json.dumps(values, sort_keys=True)
        return hashlib.md5(data_str.encode()).hexdigest()
    
    def verify_state(self, state: FactorState) -> bool:
        """
        校验状态完整性
        
        Args:
            state: 因子状态
        
        Returns:
            校验是否通过
        """
        expected_checksum = self._compute_checksum(state.values)
        return state.checksum == expected_checksum
    
    def has_valid_state(self, symbol: str, factor_name: str, max_age_days: int = 30) -> bool:
        """
        检查是否有有效的状态
        
        Args:
            symbol: 股票代码
            factor_name: 因子名称
            max_age_days: 状态最大年龄（天）
        
        Returns:
            是否有有效状态
        """
        state = self.get_latest_state(symbol, factor_name)
        
        if state is None:
            return False
        
        # 校验完整性
        if not self.verify_state(state):
            print(f"⚠️ 状态校验失败: {symbol}_{factor_name}")
            return False
        
        # 检查年龄
        try:
            state_date = datetime.strptime(state.date, "%Y-%m-%d")
            age_days = (datetime.now() - state_date).days
            
            if age_days > max_age_days:
                print(f"⚠️ 状态过期: {symbol}_{factor_name} ({age_days}天)")
                return False
        except Exception:
            return False
        
        return True


# 全局单例
_state_manager_instance = None

def get_state_manager() -> FactorStateManager:
    """获取状态管理器单例"""
    global _state_manager_instance
    if _state_manager_instance is None:
        _state_manager_instance = FactorStateManager()
    return _state_manager_instance
