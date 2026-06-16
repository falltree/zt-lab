"""
通达信统计操作函数
包含 SMA、EMA 等标准通达信函数的实现
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _sma_tdx(arr, n, m=1):
    """
    通达信标准 SMA 函数 - 递归平滑移动平均
    
    通达信SMA定义: Y = (M*X + (N-M)*Y') / N
    初始化: 第一个有效值 = 自身 (与通达信一致)
    
    参数:
        arr: 输入数组
        n: 平滑周期
        m: 权重参数，默认为1
        
    返回:
        平滑结果数组
    """
    out = np.empty(len(arr))
    out[:] = np.nan
    
    # 找到第一个有效值
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    
    if first_valid == -1:
        return out
    
    # 初始化第一个值：等于自身 (通达信标准行为)
    out[first_valid] = arr[first_valid]
    
    # 后续值用递归公式计算
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            # 当前值是NaN，继承前值
            if not np.isnan(out[i - 1]):
                out[i] = out[i - 1]
        elif not np.isnan(out[i - 1]):
            # 递归公式: SMA = (M*X + (N-M)*SMA_prev)/N
            out[i] = (m * arr[i] + (n - m) * out[i - 1]) / n
        else:
            # 前值是NaN，当前值作为新起点
            out[i] = arr[i]
    
    return out


@njit(cache=True)
def _ema_tdx(arr, n):
    """
    通达信标准 EMA 函数 - 指数移动平均
    
    参数:
        arr: 输入数组
        n: 平滑周期
        
    返回:
        指数平滑结果数组
    """
    out = np.empty(len(arr))
    out[:] = np.nan
    
    # 找到第一个有效索引
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    
    if first_valid == -1:
        return out
    
    a = 2.0 / (n + 1)
    out[first_valid] = arr[first_valid]
    
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            # 当前值是NaN，继承前值
            if not np.isnan(out[i - 1]):
                out[i] = out[i - 1]
        else:
            if np.isnan(out[i - 1]):
                out[i] = arr[i]
            else:
                out[i] = a * arr[i] + (1 - a) * out[i - 1]
    
    return out


def tdx_sma(arr, n, m=1):
    """通达信 SMA 函数"""
    return _sma_tdx(arr, n, m)


def tdx_ema(arr, n):
    """通达信 EMA 函数"""
    return _ema_tdx(arr, n)
