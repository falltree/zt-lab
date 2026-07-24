"""验证完整的递归链"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import numpy as np


def tdx_sma(arr, n, m):
    """SMA递归"""
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(1, len(arr)):
        out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    return out


def verify_recursive_chain():
    """验证递归链"""
    
    # 模拟VAR26序列（从之前的数据）
    var26_seq = np.array([
        81.54, 89.10, 85.25, 86.49, 96.28, 96.28, 95.70, 92.38, 97.90,
        81.35, 86.20, 87.42, 94.81, 89.29, 88.08, 92.93, 99.25, 98.21,
        99.10, 96.66, 97.99, 92.71, 77.58, 79.30, 82.97, 74.87, 83.24,
        74.43, 72.70
    ])
    
    print("=" * 70)
    print("递归链验证")
    print("=" * 70)
    
    print(f"\nVAR26序列 (29个值):")
    print(var26_seq)
    print(f"最后一个值: {var26_seq[-1]:.2f}")
    
    # VAR28 = SMA(VAR26, 3, 1)
    var28 = tdx_sma(var26_seq, 3, 1)
    print(f"\nVAR28 = SMA(VAR26, 3, 1):")
    print(f"VAR28最后5个值: {var28[-5:]}")
    
    # SD = SMA(VAR28, 3, 1)
    sd = tdx_sma(var28, 3, 1)
    print(f"\nSD = SMA(VAR28, 3, 1):")
    print(f"SD最后5个值: {sd[-5:]}")
    print(f"SD最后一个值: {sd[-1]:.4f}")
    
    # ZD = SMA(SD, 3, 1)
    zd = tdx_sma(sd, 3, 1)
    print(f"\nZD = SMA(SD, 3, 1):")
    print(f"ZD最后5个值: {zd[-5:]}")
    print(f"ZD最后一个值: {zd[-1]:.4f}")
    
    print(f"\n期望SD: 85.45")
    print(f"实际SD: {sd[-1]:.4f}")
    print(f"差异: {sd[-1] - 85.45:.4f}")


if __name__ == "__main__":
    verify_recursive_chain()
