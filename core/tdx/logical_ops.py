"""
通达信逻辑操作函数
包含 CROSS、COUNT、EVERY 等标准通达信函数的实现
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _cross_tdx(a, b):
    """
    通达信标准 CROSS 函数 - 上穿判断
    
    参数:
        a: 上穿数组
        b: 被上穿数组
        
    返回:
        布尔数组，True表示a上穿b
    """
    result = np.zeros(len(a), dtype=np.bool_)
    for i in range(1, len(a)):
        if not np.isnan(a[i]) and not np.isnan(a[i - 1]) and \
           not np.isnan(b[i]) and not np.isnan(b[i - 1]):
            if a[i - 1] <= b[i - 1] and a[i] > b[i]:
                result[i] = True
    return result


@njit(cache=True)
def _count_tdx(condition, n):
    """
    通达信标准 COUNT 函数 - 统计满足条件的次数
    
    参数:
        condition: 条件布尔数组
        n: 统计窗口大小
        
    返回:
        统计结果数组
    """
    result = np.zeros(len(condition))
    result[:] = np.nan
    for i in range(n - 1, len(condition)):
        count = 0
        for j in range(n):
            idx = i - n + 1 + j
            if not np.isnan(condition[idx]) and condition[idx]:
                count += 1
        result[i] = count
    return result


@njit(cache=True)
def _every_tdx(condition, n):
    """
    通达信标准 EVERY 函数 - 判断是否连续满足条件
    
    参数:
        condition: 条件布尔数组
        n: 判断窗口大小
        
    返回:
        布尔结果数组，True表示连续n期都满足条件
    """
    result = np.zeros(len(condition), dtype=np.bool_)
    result[:] = False
    for i in range(n - 1, len(condition)):
        all_true = True
        for j in range(n):
            idx = i - n + 1 + j
            if np.isnan(condition[idx]) or not condition[idx]:
                all_true = False
                break
        result[i] = all_true
    return result


def tdx_cross(a, b):
    """通达信 CROSS 函数"""
    return _cross_tdx(a, b)


def tdx_count(condition, n):
    """通达信 COUNT 函数"""
    return _count_tdx(condition, n)


def tdx_every(condition, n):
    """通达信 EVERY 函数"""
    return _every_tdx(condition, n)
