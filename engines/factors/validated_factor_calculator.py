"""
Validated Factor Calculator - 已验证因子计算器
使用 Registry 动态加载和计算所有已验证的因子组

增量计算支持：
- target_dates: 指定只计算哪些日期的因子值
"""
import polars as pl
import numpy as np
from typing import Optional, List
from datetime import date
from engines.factors.registry.factor_registry import get_registry, FactorGroupInfo


class ValidatedFactorCalculator:
    """已验证因子计算器"""
    
    def __init__(self):
        self.registry = get_registry()
        self._compute_functions = {}
        self._load_compute_functions()
    
    def _load_compute_functions(self):
        """加载所有已验证因子组的计算函数"""
        validated_groups = self.registry.list_validated_groups()
        for group in validated_groups:
            func = self.registry.get_compute_function(group.name)
            if func:
                self._compute_functions[group.name] = func
                print(f"Loaded factor group: {group.name}")
    
    def compute_all_factors(self, df: pl.DataFrame, group_names: Optional[list[str]] = None,
                           target_dates: Optional[List[date]] = None) -> pl.DataFrame:
        """
        计算所有因子
        
        Args:
            df: 原始数据（包含warmup窗口的数据）
            group_names: 要计算的因子组名称列表，None表示全部
            target_dates: 目标日期列表，只计算这些日期的因子值。None表示计算所有日期
        
        Returns:
            包含因子的DataFrame
        """
        result_df = df.clone()
        time_col = "datetime" if "datetime" in result_df.columns else "date"
        
        # 确定要计算的因子组
        groups_to_compute = group_names if group_names else list(self._compute_functions.keys())
        
        # 如果指定了目标日期，计算目标索引
        target_indices = None
        if target_dates:
            if time_col == "date":
                target_mask = result_df.select(pl.col(time_col).is_in(target_dates)).to_numpy().flatten()
            else:
                target_mask = result_df.select(pl.col(time_col).dt.date().is_in(target_dates)).to_numpy().flatten()
            target_indices = np.where(target_mask)[0]
        
        # 调用计算函数
        for group_name in groups_to_compute:
            if group_name in self._compute_functions:
                try:
                    compute_func = self._compute_functions[group_name]
                    # 尝试调用带 target_indices 参数的版本
                    import inspect
                    sig = inspect.signature(compute_func)
                    if 'target_indices' in sig.parameters:
                        result_df = compute_func(result_df, target_indices=target_indices)
                    else:
                        result_df = compute_func(result_df)
                except Exception as e:
                    print(f"Error computing factor group {group_name}: {e}")
                    import traceback
                    traceback.print_exc()
        
        # 如果指定了目标日期，只返回这些日期的结果
        if target_dates:
            if time_col == "date":
                result_df = result_df.filter(pl.col(time_col).is_in(target_dates))
            else:
                result_df = result_df.filter(pl.col(time_col).dt.date().is_in(target_dates))
        
        # 保留必要的列
        factor_names = self.get_all_factor_names()
        cols_to_keep = ["symbol", time_col] + [f for f in factor_names if f in result_df.columns]
        if "year" in result_df.columns:
            cols_to_keep.append("year")
        if "month" in result_df.columns:
            cols_to_keep.append("month")
        result_df = result_df.select(cols_to_keep)
        
        # 类型转换
        factor_cols = [c for c in result_df.columns if c not in ("symbol", time_col, "year", "month")]
        cast_exprs = {c: pl.Float32 for c in factor_cols if result_df[c].dtype == pl.Float64}
        if cast_exprs:
            result_df = result_df.cast(cast_exprs)
        
        return result_df
    
    def get_all_factor_names(self) -> list[str]:
        """获取所有已验证因子的名称"""
        return self.registry.list_all_factors()
    
    def get_group_info(self, factor_name: str) -> Optional[FactorGroupInfo]:
        """获取因子所属组的信息"""
        return self.registry.get_factor_info(factor_name)
    
    def get_group_info(self, factor_name: str) -> Optional[FactorGroupInfo]:
        """获取因子所属组的信息"""
        return self.registry.get_factor_info(factor_name)
    
    def verify_all_groups(self) -> dict[str, bool]:
        """验证所有已锁定因子组的哈希"""
        return self.registry.verify_all_groups()


# 单例模式
_calculator_instance: Optional[ValidatedFactorCalculator] = None


def get_calculator() -> ValidatedFactorCalculator:
    """获取已验证因子计算器单例"""
    global _calculator_instance
    if _calculator_instance is None:
        _calculator_instance = ValidatedFactorCalculator()
    return _calculator_instance


def compute_all_validated_factors(df: pl.DataFrame) -> pl.DataFrame:
    """便捷函数：计算所有已验证的因子"""
    return get_calculator().compute_all_factors(df)
