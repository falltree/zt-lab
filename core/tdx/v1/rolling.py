"""
TDX Rolling Operations v1 - 已冻结版本
一旦发布，永不修改
"""
import numpy as np

def tdx_sum_v1(arr: np.ndarray, n: int) -> np.ndarray:
    """通达信SUM函数 v1"""
    result = np.empty(len(arr))
    result[:] = np.nan
    
    for i in range(len(arr)):
        if i < n - 1:
            s = 0.0
            for j in range(i + 1):
                if not np.isnan(arr[j]):
                    s += arr[j]
            result[i] = s
        else:
            s = 0.0
            for j in range(n):
                val = arr[i - n + 1 + j]
                if not np.isnan(val):
                    s += val
            result[i] = s
    
    return result

def tdx_llv_v1(arr: np.ndarray, n: int) -> np.ndarray:
    """通达信LLV函数 v1"""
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

def tdx_hhv_v1(arr: np.ndarray, n: int) -> np.ndarray:
    """通达信HHV函数 v1"""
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

def tdx_ma_v1(arr: np.ndarray, n: int) -> np.ndarray:
    """通达信MA函数 v1"""
    result = np.empty(len(arr))
    result[:] = np.nan
    
    for i in range(len(arr)):
        if i < n - 1:
            s = 0.0
            count = 0
            for j in range(i + 1):
                if not np.isnan(arr[j]):
                    s += arr[j]
                    count += 1
            if count > 0:
                result[i] = s / count
        else:
            s = 0.0
            for j in range(n):
                val = arr[i - n + 1 + j]
                if not np.isnan(val):
                    s += val
            result[i] = s / n
    
    return result

def tdx_sma_v1(arr: np.ndarray, n: int, m: int = 1) -> np.ndarray:
    """通达信SMA函数 v1"""
    result = np.empty(len(arr))
    result[:] = np.nan
    
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    
    if first_valid == -1:
        return result
    
    result[first_valid] = arr[first_valid]
    
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            result[i] = result[i-1]
        else:
            result[i] = (m * arr[i] + (n - m) * result[i-1]) / n
    
    return result
