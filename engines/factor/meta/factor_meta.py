"""
Factor Meta - 因子元信息定义
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


class FactorCategory(Enum):
    """因子类别"""
    TREND = "trend"
    MOMENTUM = "momentum"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    BREAKOUT = "breakout"
    REVERSION = "reversion"
    MICROSTRUCTURE = "microstructure"
    EVENT = "event"
    REGIME = "regime"


class FactorType(Enum):
    """因子类型"""
    TIMING = "timing"
    STRENGTH = "strength"
    STATE = "state"
    CONFIRMATION = "confirmation"


@dataclass
class FactorSpec:
    """
    因子规格定义
    
    包含因子的所有元信息，用于系统理解和管理因子
    """
    name: str
    family: str
    category: FactorCategory
    inputs: List[str]
    windows: List[int]
    shared_with: List[str] = field(default_factory=list)
    regime: List[str] = field(default_factory=list)
    event_type: str = "continuous"
    output: str = "continuous"
    complexity: str = "low"
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'name': self.name,
            'family': self.family,
            'category': self.category.value if isinstance(self.category, FactorCategory) else self.category,
            'inputs': self.inputs,
            'windows': self.windows,
            'shared_with': self.shared_with,
            'regime': self.regime,
            'event_type': self.event_type,
            'output': self.output,
            'complexity': self.complexity,
            'description': self.description
        }


class FactorMeta:
    """
    因子元信息管理器
    """
    
    _specs: Dict[str, FactorSpec] = {}
    
    @classmethod
    def register(cls, spec: FactorSpec) -> None:
        """
        注册因子规格
        
        Args:
            spec: 因子规格
        """
        cls._specs[spec.name] = spec
    
    @classmethod
    def get(cls, name: str) -> Optional[FactorSpec]:
        """
        获取因子规格
        
        Args:
            name: 因子名称
            
        Returns:
            因子规格
        """
        return cls._specs.get(name)
    
    @classmethod
    def get_by_family(cls, family: str) -> List[FactorSpec]:
        """
        获取指定家族的所有因子
        
        Args:
            family: 因子族名称
            
        Returns:
            因子规格列表
        """
        return [spec for spec in cls._specs.values() if spec.family == family]
    
    @classmethod
    def get_by_category(cls, category: FactorCategory) -> List[FactorSpec]:
        """
        获取指定类别的所有因子
        
        Args:
            category: 因子类别
            
        Returns:
            因子规格列表
        """
        return [spec for spec in cls._specs.values() 
                if (isinstance(spec.category, FactorCategory) and spec.category == category) 
                or spec.category == category.value]
    
    @classmethod
    def get_all_names(cls) -> List[str]:
        """获取所有已注册的因子名称"""
        return list(cls._specs.keys())
    
    @classmethod
    def get_all_specs(cls) -> List[FactorSpec]:
        """获取所有已注册的因子规格"""
        return list(cls._specs.values())
    
    @classmethod
    def exists(cls, name: str) -> bool:
        """检查因子是否已注册"""
        return name in cls._specs
    
    @classmethod
    def clear(cls) -> None:
        """清空所有注册的因子"""
        cls._specs.clear()
    
    @classmethod
    def load_default_factors(cls) -> None:
        """加载默认因子"""
        from engines.factor.families.trend_family import TrendFamily
        from engines.factor.families.momentum_family import MomentumFamily
        from engines.factor.families.volatility_family import VolatilityFamily
        from engines.factor.families.volume_family import VolumeFamily
        
        # 注册趋势因子
        for factor_name in TrendFamily.get_all_factors():
            cls.register(FactorSpec(
                name=factor_name,
                family='trend',
                category=FactorCategory.TREND,
                inputs=['close'],
                windows=[5, 10, 20, 60],
                description=f"Trend factor: {factor_name}"
            ))
        
        # 注册动量因子
        for factor_name in MomentumFamily.get_all_factors():
            cls.register(FactorSpec(
                name=factor_name,
                family='momentum',
                category=FactorCategory.MOMENTUM,
                inputs=['close'],
                windows=[5, 10, 20, 60],
                description=f"Momentum factor: {factor_name}"
            ))
        
        # 注册波动率因子
        for factor_name in VolatilityFamily.get_all_factors():
            cls.register(FactorSpec(
                name=factor_name,
                family='volatility',
                category=FactorCategory.VOLATILITY,
                inputs=['close', 'high', 'low'],
                windows=[5, 10, 20, 60],
                description=f"Volatility factor: {factor_name}"
            ))
        
        # 注册成交量因子
        for factor_name in VolumeFamily.get_all_factors():
            cls.register(FactorSpec(
                name=factor_name,
                family='volume',
                category=FactorCategory.VOLUME,
                inputs=['close', 'volume'],
                windows=[5, 10, 20, 60],
                description=f"Volume factor: {factor_name}"
            ))
