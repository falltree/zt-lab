"""测试SMA的不同初始化方式"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import numpy as np


def tdx_sma_v1(arr, n, m):
    """版本1：当前实现 - NaN保持，0初始化"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    out[0] = arr[0] if not np.isnan(arr[0]) else np.nan
    
    for i in range(1, len(arr)):
        if np.isnan(arr[i]):
            out[i] = out[i-1]
        elif np.isnan(out[i-1]):
            out[i] = arr[i]
        else:
            out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


def tdx_sma_v2(arr, n, m):
    """版本2：通达信标准 - 第一个值=第一个有效输入"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    # 找第一个有效值
    first_valid = 0
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_valid = i
            break
    else:
        return out
    
    # 第一个有效值
    out[first_valid] = arr[first_valid]
    
    # 从第一个有效值的下一个开始递归
    for i in range(first_valid + 1, len(arr)):
        if np.isnan(arr[i]):
            out[i] = out[i-1]
        elif np.isnan(out[i-1]):
            out[i] = arr[i]
        else:
            out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


def tdx_sma_v3(arr, n, m):
    """版本3：简化为0初始化，第一个值特殊处理"""
    out = np.zeros_like(arr, dtype=np.float64)
    
    if len(arr) == 0:
        return out
    
    for i in range(1, len(arr)):
        out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


# 测试
test_data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

print("=" * 70)
print("SMA初始化方式测试")
print("=" * 70)

print(f"\n输入: {test_data}")

v1 = tdx_sma_v1(test_data, 3, 1)
print(f"\n版本1 (NaN保护): {v1}")

v2 = tdx_sma_v2(test_data, 3, 1)
print(f"版本2 (第一个有效值): {v2}")

v3 = tdx_sma_v3(test_data, 3, 1)
print(f"版本3 (简化0初始化): {v3}")

# 检查差异
print(f"\n版本1 vs 版本2 差异: {np.abs(v1 - v2).max()}")
print(f"版本1 vs 版本3 差异: {np.abs(v1 - v3).max()}")
print(f"版本2 vs 版本3 差异: {np.abs(v2 - v3).max()}")

# 期望值
print(f"\n期望: [10, 13.33, 18.89, 25.93, 33.95]")
