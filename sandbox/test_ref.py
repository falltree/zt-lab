"""检查REF实现"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import numpy as np


def tdx_ref(arr, n):
    """REF向前引用"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if n > 0:
        # 向前引用：REF(X,1)表示X昨天的值
        # 即向前移动n位
        for i in range(len(arr)):
            if i >= n:
                out[i] = arr[i - n]
    else:
        # 向后引用
        n = -n
        for i in range(len(arr)):
            if i < len(arr) - n:
                out[i] = arr[i + n]
    
    return out


# 测试
test = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

print("=" * 70)
print("REF实现测试")
print("=" * 70)

print(f"\n输入: {test}")

ref1 = tdx_ref(test, 1)
print(f"REF(test, 1): {ref1}")

ref2 = tdx_ref(test, 2)
print(f"REF(test, 2): {ref2}")

# 期望：REF(test, 1) = [nan, 10, 20, 30, 40]
print(f"\n期望REF(test,1): [nan, 10, 20, 30, 40]")
