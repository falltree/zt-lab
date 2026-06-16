"""
Factor Registry - 因子注册表
管理所有因子的注册和元信息
"""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum


class FactorType(Enum):
    TREND = "trend"
    MOMENTUM = "momentum"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    BREAKOUT = "breakout"
    REVERSION = "reversion"


@dataclass
class FactorSpec:
    name: str
    factor_type: FactorType
    description: str
    dependencies: List[str] = field(default_factory=list)
    window_sizes: List[int] = field(default_factory=list)
    valid_freqs: List[str] = field(default_factory=lambda: ["daily", "min60"])
    version: str = "1.0.0"


class FactorRegistry:
    """
    因子注册表
    管理所有已注册的因子
    """
    
    _factors: Dict[str, FactorSpec] = {}
    
    @classmethod
    def register(cls, spec: FactorSpec) -> None:
        """
        注册一个因子
        """
        cls._factors[spec.name] = spec
    
    @classmethod
    def get(cls, name: str) -> Optional[FactorSpec]:
        """
        获取因子信息
        """
        return cls._factors.get(name)
    
    @classmethod
    def list_all(cls) -> List[str]:
        """
        列出所有已注册的因子
        """
        return list(cls._factors.keys())
    
    @classmethod
    def list_by_type(cls, factor_type: FactorType) -> List[str]:
        """
        按类型列出因子
        """
        return [
            name for name, spec in cls._factors.items()
            if spec.factor_type == factor_type
        ]
    
    @classmethod
    def validate(cls, factor_name: str) -> bool:
        """
        验证因子是否已注册
        """
        return factor_name in cls._factors


# 预注册一些基础因子
def _register_default_factors():
    """
    预注册默认因子
    """
    # 趋势因子
    for window in [5, 10, 20, 60]:
        FactorRegistry.register(FactorSpec(
            name=f"ma{window}",
            factor_type=FactorType.TREND,
            description=f"移动平均线 (MA{window})",
            dependencies=["close"],
            window_sizes=[window]
        ))
    
    # 动量因子
    for window in [5, 10, 20, 60]:
        FactorRegistry.register(FactorSpec(
            name=f"mom{window}",
            factor_type=FactorType.MOMENTUM,
            description=f"动量因子 (MOM{window})",
            dependencies=["close"],
            window_sizes=[window]
        ))
    
    # 波动率因子
    for window in [5, 10, 20, 60]:
        FactorRegistry.register(FactorSpec(
            name=f"std{window}",
            factor_type=FactorType.VOLATILITY,
            description=f"标准差 (STD{window})",
            dependencies=["close"],
            window_sizes=[window]
        ))
    
    # 成交量因子
    for window in [5, 10, 20, 60]:
        FactorRegistry.register(FactorSpec(
            name=f"vol{window}",
            factor_type=FactorType.VOLUME,
            description=f"成交量平均 (VOL{window})",
            dependencies=["volume"],
            window_sizes=[window]
        ))


# 初始化
_register_default_factors()
