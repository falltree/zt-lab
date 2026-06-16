#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
46个因子模块 - 统一计算所有46个因子
"""
import polars as pl
import sys
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from engines.factors_46 import compute_all_factors


def register():
    return {
        "name": "factor_46",
        "priority": 100,
        "run": compute_factors
    }


def compute_factors(df):
    """
    计算所有46个因子
    
    Args:
        df: 原始数据 DataFrame (必须包含 date, symbol_index, open, high, low, close, volume, amount
    
    Returns:
        包含所有因子的 DataFrame
    """
    if df is None:
        return None
    
    print("[factor_46] 开始计算46个因子...")
    
    # 使用现有的 compute_all_factors 函数
    result = compute_all_factors(df, "daily")
    
    print(f'[factor_46]: 因子计算完成，结果形状: {result.shape}')
    print(f'[factor_46]: 列名: {result.columns}')
    
    return result
