"""
通达信引用操作函数
包含 REF、BARSLAST 等标准通达信函数的实现
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _ref_tdx(arr, n):
    """
    通达信标准 REF 函数 - 引用n日前的值
    
    参数:
        arr: 输入数组
        n: 引用周期
        
    返回:
        引用结果数组
    """
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(n, len(arr)):
        result[i] = arr[i - n]
    return result


@njit(cache=True)
def _barslast_tdx(condition):
    """
    通达信标准 BARSLAST 函数 - 上一次条件成立到现在的周期数
    
    参数:
        condition: 条件布尔数组
        
    返回:
        周期数数组
    """
    result = np.zeros(len(condition))
    result[:] = np.nan
    last_true = -1
    for i in range(len(condition)):
        if not np.isnan(condition[i]) and condition[i]:
            last_true = i
            result[i] = 0
        elif last_true != -1:
            result[i] = i - last_true
    return result


def tdx_ref(arr, n):
    """通达信 REF 函数"""
    return _ref_tdx(arr, n)


def tdx_barslast(condition):
    """通达信 BARSLAST 函数"""
    return _barslast_tdx(condition)
