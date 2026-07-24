"""测试SMA不同初始化"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import numpy as np


def tdx_sma_0(arr, n, m):
    """用0初始化"""
    out = np.zeros_like(arr, dtype=np.float64)
    
    for i in range(1, len(arr)):
        out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


def tdx_sma_nan(arr, n, m):
    """用NaN初始化"""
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


def tdx_sma_first(arr, n, m):
    """找到第一个有效值后开始递归"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    # 找第一个有效索引
    first_idx = -1
    for i in range(len(arr)):
        if not np.isnan(arr[i]):
            first_idx = i
            break
    
    if first_idx == -1:
        return out
    
    out[first_idx] = arr[first_idx]
    
    for i in range(first_idx + 1, len(arr)):
        if np.isnan(arr[i]):
            out[i] = out[i-1]
        else:
            out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


# 测试VAR26的递归
# 假设VAR26 = 77.58
var26 = np.array([77.58] * 10)

print("=" * 70)
print("VAR26的SMA递归测试")
print("=" * 70)

print(f"\nVAR26输入: {var26}")

v0 = tdx_sma_0(var26, 3, 1)
print(f"\n0初始化: {v0}")
print(f"第5个值: {v0[4]:.4f}")

vnan = tdx_sma_nan(var26, 3, 1)
print(f"\nNaN初始化: {vnan}")
print(f"第5个值: {vnan[4]:.4f}")

vfirst = tdx_sma_first(var26, 3, 1)
print(f"\n第一个有效值初始化: {vfirst}")
print(f"第5个值: {vfirst[4]:.4f}")

print(f"\n期望SD约等于 85.45")
print(f"0初始化: 77.58")
print(f"因为: 77.58 * (1 + 2/3 + 4/9...) ≈ 77.58 * 3 = 232.74? 不对")
print(f"实际上: Y[n] = a*X + (1-a)*Y[n-1]")
print(f"稳态值 = X * a / (1 - (1-a)) = X")
