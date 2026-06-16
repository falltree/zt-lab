"""
TDX Recursive Functions - 递归型指标函数
严格按照通达信公式实现

关键：这些函数都是递归状态型指标，不是rolling指标
使用 Numba JIT 加速计算
"""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _sma_numba(arr, n, m, out):
    """Numba加速的SMA计算"""
    n_len = len(arr)
    for i in range(n_len):
        if i == 0:
            if not np.isnan(arr[i]):
                out[i] = arr[i]
            else:
                out[i] = np.nan
        else:
            if np.isnan(arr[i]):
                out[i] = out[i-1]
            elif np.isnan(out[i-1]):
                out[i] = arr[i]
            else:
                out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    return out


@njit(cache=True)
def _ema_numba(arr, n, out):
    """Numba加速的EMA计算"""
    n_len = len(arr)
    alpha = 2.0 / (n + 1)
    for i in range(n_len):
        if i == 0:
            if not np.isnan(arr[i]):
                out[i] = arr[i]
            else:
                out[i] = np.nan
        else:
            if np.isnan(arr[i]):
                out[i] = out[i-1]
            elif np.isnan(out[i-1]):
                out[i] = arr[i]
            else:
                out[i] = alpha * arr[i] + (1 - alpha) * out[i-1]
    return out


@njit(cache=True)
def _dma_numba(arr, n, out):
    """Numba加速的DMA计算"""
    n_len = len(arr)
    alpha = 1.0 / n
    for i in range(n_len):
        if i == 0:
            if not np.isnan(arr[i]):
                out[i] = arr[i]
            else:
                out[i] = np.nan
        else:
            if np.isnan(arr[i]):
                out[i] = out[i-1]
            elif np.isnan(out[i-1]):
                out[i] = arr[i]
            else:
                out[i] = alpha * arr[i] + (1 - alpha) * out[i-1]
    return out


@njit(cache=True)
def _ref_numba(arr, n, out):
    """Numba加速的REF函数"""
    n_len = len(arr)
    if n < 0:
        n = -n
        for i in range(n_len):
            if i < n_len - n:
                out[i] = arr[i + n]
            else:
                out[i] = np.nan
    else:
        for i in range(n_len):
            if i >= n:
                out[i] = arr[i - n]
            else:
                out[i] = np.nan
    return out


@njit(cache=True)
def _llv_numba(arr, n, out):
    """Numba加速的LLV函数"""
    n_len = len(arr)
    for i in range(n_len):
        start = i - n + 1
        if start < 0:
            start = 0
        min_val = np.nan
        for j in range(start, i + 1):
            val = arr[j]
            if not np.isnan(val):
                if np.isnan(min_val) or val < min_val:
                    min_val = val
        out[i] = min_val if not np.isnan(min_val) else np.nan
    return out


@njit(cache=True)
def _hhv_numba(arr, n, out):
    """Numba加速的HHV函数"""
    n_len = len(arr)
    for i in range(n_len):
        start = i - n + 1
        if start < 0:
            start = 0
        max_val = np.nan
        for j in range(start, i + 1):
            val = arr[j]
            if not np.isnan(val):
                if np.isnan(max_val) or val > max_val:
                    max_val = val
        out[i] = max_val if not np.isnan(max_val) else np.nan
    return out


@njit(cache=True)
def _sum_numba(arr, n, out):
    """Numba加速的SUM函数（通达信累计模式）"""
    n_len = len(arr)
    for i in range(n_len):
        if i < n - 1:
            start = 0
        else:
            start = i - n + 1
        sum_val = 0.0
        has_val = False
        for j in range(start, i + 1):
            val = arr[j]
            if not np.isnan(val):
                sum_val += val
                has_val = True
        out[i] = sum_val if has_val else np.nan
    return out


def tdx_sma(arr: np.ndarray, n: int, m: int) -> np.ndarray:
    """
    通达信SMA函数

    公式: Y = (M * X + (N - M) * Y') / N

    注意：这是递归公式，不是rolling mean
    自动使用Numba加速

    Args:
        arr: 输入数组
        n: 周期
        m: 权重因子

    Returns:
        SMA结果数组
    """
    out = np.empty(len(arr), dtype=np.float64)
    out[:] = np.nan
    return _sma_numba(arr.astype(np.float64), n, m, out)


def tdx_ema(arr: np.ndarray, n: int) -> np.ndarray:
    """
    通达信EMA函数

    公式: EMA = (2 / (N + 1)) * X + (N - 1) / (N + 1)) * EMA_prev

    注意：这是递归公式，与ewm(adjust=False)等价
    自动使用Numba加速

    Args:
        arr: 输入数组
        n: 周期

    Returns:
        EMA结果数组
    """
    out = np.empty(len(arr), dtype=np.float64)
    out[:] = np.nan
    return _ema_numba(arr.astype(np.float64), n, out)


def tdx_dma(arr: np.ndarray, n: float) -> np.ndarray:
    """
    通达信DMA函数

    公式: DMA = (1/N) * X + (N-1)/N) * DMA_prev

    自动使用Numba加速

    Args:
        arr: 输入数组
        n: 平滑因子

    Returns:
        DMA结果数组
    """
    out = np.empty(len(arr), dtype=np.float64)
    out[:] = np.nan
    return _dma_numba(arr.astype(np.float64), n, out)


def tdx_ref(arr: np.ndarray, n: int) -> np.ndarray:
    """
    通达信REF函数 - 向前引用

    Args:
        arr: 输入数组
        n: 引用周期

    Returns:
        REF结果数组（向前移n位）
    """
    out = np.empty(len(arr), dtype=np.float64)
    out[:] = np.nan
    return _ref_numba(arr.astype(np.float64), n, out)


def tdx_llv(arr: np.ndarray, n: int) -> np.ndarray:
    """
    通达信LLV函数 - N日内最低值

    注意：这个是rolling指标，不是递归的
    自动使用Numba加速

    Args:
        arr: 输入数组
        n: 周期

    Returns:
        LLV结果数组
    """
    out = np.empty(len(arr), dtype=np.float64)
    out[:] = np.nan
    return _llv_numba(arr.astype(np.float64), n, out)


def tdx_hhv(arr: np.ndarray, n: int) -> np.ndarray:
    """
    通达信HHV函数 - N日内最高值

    注意：这个是rolling指标，不是递归的
    自动使用Numba加速

    Args:
        arr: 输入数组
        n: 周期

    Returns:
        HHV结果数组
    """
    out = np.empty(len(arr), dtype=np.float64)
    out[:] = np.nan
    return _hhv_numba(arr.astype(np.float64), n, out)


def tdx_sum(arr: np.ndarray, n: int) -> np.ndarray:
    """
    通达信SUM函数 - N日内求和

    注意：通达信SUM在窗口不足N天时是累计模式
    自动使用Numba加速

    Args:
        arr: 输入数组
        n: 周期

    Returns:
        SUM结果数组
    """
    out = np.empty(len(arr), dtype=np.float64)
    out[:] = np.nan
    return _sum_numba(arr.astype(np.float64), n, out)


def verify_sma():
    """验证SMA实现"""
    print("=" * 70)
    print("SMA函数验证")
    print("=" * 70)
    
    # 测试数据
    test_data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    
    print(f"\n输入数据: {test_data}")
    
    # SMA(X, 3, 1)
    result = tdx_sma(test_data, 3, 1)
    print(f"SMA(X,3,1): {result}")
    
    # 手动计算验证
    # Y[0] = 10
    # Y[1] = (1*20 + 2*10) / 3 = 40/3 = 13.33
    # Y[2] = (1*30 + 2*13.33) / 3 = 56.67/3 = 18.89
    # Y[3] = (1*40 + 2*18.89) / 3 = 77.78/3 = 25.93
    # Y[4] = (1*50 + 2*25.93) / 3 = 101.85/3 = 33.95
    
    print(f"\n期望值:")
    print(f"Y[0] = 10.00")
    print(f"Y[1] = (1*20 + 2*10) / 3 = 13.33")
    print(f"Y[2] = (1*30 + 2*13.33) / 3 = 18.89")
    print(f"Y[3] = (1*40 + 2*18.89) / 3 = 25.93")
    print(f"Y[4] = (1*50 + 2*25.93) / 3 = 33.95")


if __name__ == "__main__":
    verify_sma()
