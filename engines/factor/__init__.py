"""
Factor Engine - 因子引擎（旧路径转发）
所有因子相关现在统一在 factors/ 目录下
"""
# 为了兼容性，转发到新路径
from ..factors.factor_engine import FactorEngine

__all__ = ["FactorEngine"]
