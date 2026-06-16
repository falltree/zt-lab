"""
Factor Classifier - 因子分类器
自动分析因子特征并进行分类
"""
from typing import List, Dict, Optional
import re

from engines.factor.meta.factor_meta import FactorSpec, FactorMeta, FactorCategory


class FactorClassifier:
    """
    因子分类器
    自动分析输入字段、rolling结构、事件逻辑等特征
    """
    
    @classmethod
    def classify_by_inputs(cls, inputs: List[str]) -> FactorCategory:
        """
        根据输入字段分类
        
        Args:
            inputs: 输入字段列表
            
        Returns:
            因子类别
        """
        inputs_set = set(inputs)
        
        # 价格类输入
        price_inputs = {'close', 'open', 'high', 'low'}
        if inputs_set & price_inputs:
            # 有成交量 -> 可能是volume类
            if inputs_set & {'volume', 'amount'}:
                return FactorCategory.VOLUME
            # 只有价格 -> 趋势/动量/波动率
            return FactorCategory.TREND
        
        # 成交量类输入
        if 'volume' in inputs_set or 'amount' in inputs_set:
            return FactorCategory.VOLUME
        
        # 市场状态类
        if 'regime' in inputs_set or 'state' in inputs_set:
            return FactorCategory.REGIME
        
        return FactorCategory.MOMENTUM
    
    @classmethod
    def classify_by_name(cls, name: str) -> Optional[FactorCategory]:
        """
        根据因子名称推断类别
        
        Args:
            name: 因子名称
            
        Returns:
            可能的因子类别
        """
        name_lower = name.lower()
        
        # 趋势类关键词
        trend_keywords = ['ma', 'ema', 'sma', 'trend', 'adx', 'dmi', 'trix']
        for kw in trend_keywords:
            if kw in name_lower:
                return FactorCategory.TREND
        
        # 动量类关键词
        momentum_keywords = ['mom', 'momentum', 'roc', 'rsi', 'cci', 'kdj', 'macd']
        for kw in momentum_keywords:
            if kw in name_lower:
                return FactorCategory.MOMENTUM
        
        # 波动率类关键词
        volatility_keywords = ['std', 'volatility', 'atr', 'bb', 'bollinger', 'vix']
        for kw in volatility_keywords:
            if kw in name_lower:
                return FactorCategory.VOLATILITY
        
        # 成交量类关键词
        volume_keywords = ['vol', 'volume', 'obv', 'vwap', 'amount']
        for kw in volume_keywords:
            if kw in name_lower:
                return FactorCategory.VOLUME
        
        # 突破类关键词
        breakout_keywords = ['breakout', 'break', 'pivot', 'channel']
        for kw in breakout_keywords:
            if kw in name_lower:
                return FactorCategory.BREAKOUT
        
        # 反转类关键词
        reversion_keywords = ['reversion', 'reverse', 'oversold', 'overbought', 'bias']
        for kw in reversion_keywords:
            if kw in name_lower:
                return FactorCategory.REVERSION
        
        return None
    
    @classmethod
    def classify_by_window(cls, windows: List[int]) -> str:
        """
        根据窗口大小推断特征
        
        Args:
            windows: 窗口大小列表
            
        Returns:
            特征描述
        """
        if not windows:
            return "unknown"
        
        avg_window = sum(windows) / len(windows)
        
        if avg_window <= 5:
            return "short_term"
        elif avg_window <= 20:
            return "medium_term"
        elif avg_window <= 60:
            return "long_term"
        else:
            return "very_long_term"
    
    @classmethod
    def analyze_factor(cls, name: str, inputs: List[str], 
                      windows: List[int]) -> Dict[str, any]:
        """
        综合分析因子
        
        Args:
            name: 因子名称
            inputs: 输入字段
            windows: 窗口大小
            
        Returns:
            分析结果
        """
        category_by_name = cls.classify_by_name(name)
        category_by_inputs = cls.classify_by_inputs(inputs)
        time_feature = cls.classify_by_window(windows)
        
        # 综合判断类别
        final_category = category_by_name or category_by_inputs
        
        return {
            'name': name,
            'category': final_category.value if final_category else 'unknown',
            'category_by_name': category_by_name.value if category_by_name else None,
            'category_by_inputs': category_by_inputs.value if category_by_inputs else None,
            'time_feature': time_feature,
            'inputs': inputs,
            'windows': windows,
            'confidence': 1.0 if category_by_name else 0.5 if category_by_inputs else 0.0
        }
    
    @classmethod
    def auto_register(cls, name: str, inputs: List[str], 
                     windows: List[int]) -> FactorSpec:
        """
        自动分析并注册因子
        
        Args:
            name: 因子名称
            inputs: 输入字段
            windows: 窗口大小
            
        Returns:
            创建的因子规格
        """
        analysis = cls.analyze_factor(name, inputs, windows)
        
        spec = FactorSpec(
            name=name,
            family=analysis['category'],
            category=FactorCategory(analysis['category']) if analysis['category'] != 'unknown' else FactorCategory.MOMENTUM,
            inputs=inputs,
            windows=windows,
            description=f"Auto-classified {analysis['time_feature']} factor"
        )
        
        FactorMeta.register(spec)
        
        return spec
