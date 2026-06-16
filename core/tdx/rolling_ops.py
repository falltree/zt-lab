"""
通达信滚动操作函数
包含 SUM、MA、HHV、LLV 等标准通达信函数的实现
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _sum_tdx(arr, n):
    """
    通达信标准 SUM 函数 - 滑动窗口求和（累计模式）
    
    通达信 SUM(X,N) 的真实行为：
    - 窗口不足N天时，返回累计值（min_periods=1）
    - 窗口达到N天后，返回固定窗口rolling sum
    
    参数:
        arr: 输入数组
        n: 窗口大小
        
    返回:
        求和结果数组
    """
    result = np.zeros(len(arr))
    result[:] = np.nan
    for i in range(len(arr)):
        if i < n - 1:
            # 窗口不足N天：累计模式
            sum_val = 0.0
            for j in range(i + 1):
                if not np.isnan(arr[j]):
                    sum_val += arr[j]
            result[i] = sum_val
        else:
            # 窗口达到N天：固定窗口模式
            sum_val = 0.0
            for j in range(n):
                val = arr[i - n + 1 + j]
                if not np.isnan(val):
                    sum_val += val
            result[i] = sum_val
    return result


@njit(cache=True)
def _ma_tdx(arr, n):
    """
    通达信标准 MA 函数 - 简单滑动平均
    
    通达信MA的行为：
    - 窗口内必须全部为有效值才计算
    - 窗口内有NaN则结果为NaN
    
    参数:
        arr: 输入数组
        n: 窗口大小
        
    返回:
        平均结果数组
    """
    result = np.empty(len(arr))
    result[:] = np.nan
    for i in range(n - 1, len(arr)):
        valid = True
        s = 0.0
        for j in range(i - n + 1, i + 1):
            if np.isnan(arr[j]):
                valid = False
                break
            s += arr[j]
        if valid:
            result[i] = s / n
    return result


@njit(cache=True)
def _hhv_tdx(arr, n):
    """
    通达信标准 HHV 函数 - 滑动窗口最高值
    
    参数:
        arr: 输入数组
        n: 窗口大小
        
    返回:
        最高值结果数组
    """
    result = np.empty(len(arr))
    result[:] = np.nan
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        max_val = -np.inf
        has_valid = False
        for j in range(start, i + 1):
            if not np.isnan(arr[j]):
                if arr[j] > max_val:
                    max_val = arr[j]
                has_valid = True
        if has_valid:
            result[i] = max_val
    return result


@njit(cache=True)
def _llv_tdx(arr, n):
    """
    通达信标准 LLV 函数 - 滑动窗口最低值
    
    参数:
        arr: 输入数组
        n: 窗口大小
        
    返回:
        最低值结果数组
    """
    result = np.empty(len(arr))
    result[:] = np.nan
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        min_val = np.inf
        has_valid = False
        for j in range(start, i + 1):
            if not np.isnan(arr[j]):
                if arr[j] < min_val:
                    min_val = arr[j]
                has_valid = True
        if has_valid:
            result[i] = min_val
    return result


@njit(cache=True)
def _std_tdx(arr, n):
    """
    通达信标准 STD 函数 - 总体标准差
    
    通达信 STD(X,N) 的行为：
    - 窗口内必须全部为有效值才计算
    - 使用总体标准差（除以N），不是样本标准差（除以N-1）
    
    参数:
        arr: 输入数组
        n: 窗口大小
        
    返回:
        标准差结果数组
    """
    result = np.empty(len(arr))
    result[:] = np.nan
    for i in range(n - 1, len(arr)):
        valid = True
        s = 0.0
        for j in range(i - n + 1, i + 1):
            if np.isnan(arr[j]):
                valid = False
                break
            s += arr[j]
        if valid:
            mean_val = s / n
            var_sum = 0.0
            for j in range(i - n + 1, i + 1):
                diff = arr[j] - mean_val
                var_sum += diff * diff
            result[i] = np.sqrt(var_sum / n)
    return result


@njit(cache=True)
def _avedev_tdx(arr, n):
    """
    通达信标准 AVEDEV 函数 - 平均绝对偏差
    
    通达信 AVEDEV(X,N) 的行为：
    - 窗口内必须全部为有效值才计算
    - 计算 MA(X,N) 后，各值与MA的绝对偏差的平均
    
    参数:
        arr: 输入数组
        n: 窗口大小
        
    返回:
        平均绝对偏差结果数组
    """
    result = np.empty(len(arr))
    result[:] = np.nan
    for i in range(n - 1, len(arr)):
        valid = True
        s = 0.0
        for j in range(i - n + 1, i + 1):
            if np.isnan(arr[j]):
                valid = False
                break
            s += arr[j]
        if valid:
            mean_val = s / n
            abs_sum = 0.0
            for j in range(i - n + 1, i + 1):
                abs_sum += abs(arr[j] - mean_val)
            result[i] = abs_sum / n
    return result


def tdx_sum(arr, n):
    """通达信 SUM 函数"""
    return _sum_tdx(arr, n)


def tdx_ma(arr, n):
    """通达信 MA 函数"""
    return _ma_tdx(arr, n)


def tdx_hhv(arr, n):
    """通达信 HHV 函数"""
    return _hhv_tdx(arr, n)


def tdx_llv(arr, n):
    """通达信 LLV 函数"""
    return _llv_tdx(arr, n)


def tdx_std(arr, n):
    """通达信 STD 函数 - 总体标准差"""
    return _std_tdx(arr, n)


def tdx_avedev(arr, n):
    """通达信 AVEDEV 函数 - 平均绝对偏差"""
    return _avedev_tdx(arr, n)
