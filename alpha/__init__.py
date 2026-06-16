"""
Alpha 模块 - 事件因子生成、结构化Alpha、审计系统
"""

__version__ = '1.0.0'

from alpha.event_generator import EventGenerator
from alpha.alpha_generator import AlphaGenerator
from alpha.alpha_audit import alpha_pre_audit
from alpha.alpha_combiner import combine_alphas
from alpha.alpha_registry import AlphaRegistry

__all__ = [
    'EventGenerator',
    'AlphaGenerator',
    'alpha_pre_audit',
    'combine_alphas',
    'AlphaRegistry'
]
