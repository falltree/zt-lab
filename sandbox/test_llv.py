"""检查LLV/HHV实现"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import numpy as np
import pandas as pd


def tdx_llv_v1(arr, n):
    """版本1：当前实现"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            out[i] = np.min(valid)
    
    return out


def tdx_llv_v2(arr, n):
    """版本2：通达信方式 - 窗口内任何一个NaN则结果NaN"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    for i in range(len(arr)):
        if i < n - 1:
            # 窗口不足n天，返回nan
            out[i] = np.nan
        else:
            window = arr[i-n+1:i+1]
            if np.any(np.isnan(window)):
                out[i] = np.nan
            else:
                out[i] = np.min(window)
    
    return out


# 测试数据 - 模拟实际场景
test_low = np.array([35.0, 34.0, 33.0, 32.0, 31.0, 30.0, 31.0, 32.0, 33.0, 34.0])

print("=" * 70)
print("LLV实现测试")
print("=" * 70)

print(f"\n输入数据: {test_low}")

v1 = tdx_llv_v1(test_low, 3)
print(f"\n版本1 (min_periods=1): {v1}")

v2 = tdx_llv_v2(test_low, 3)
print(f"版本2 (严格n天窗口): {v2}")

print(f"\n差异: {np.abs(v1 - v2)}")

# 用Pandas验证
s = pd.Series(test_low)
pd_llv = s.rolling(3, min_periods=1).min().values
print(f"\nPandas rolling(3, min_periods=1): {pd_llv}")
