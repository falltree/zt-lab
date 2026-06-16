"""
TDX EMA Operations v1 - 已冻结版本
一旦发布，永不修改
"""
import numpy as np

def tdx_ema_v1(arr: np.ndarray, n: int) -> np.ndarray:
    """通达信EMA函数 v1"""
    result = np.empty(len(arr))
    result[:] = np.nan
    
    first_valid = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    
    if first_valid == -1:
        return result
    
    alpha = 2.0 / (n + 1)
    result[first_valid] = arr[first_valid]
    
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            result[i] = result[i-1]
        else:
            result[i] = alpha * arr[i] + (1 - alpha) * result[i-1]
    
    return result
