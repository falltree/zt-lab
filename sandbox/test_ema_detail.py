#!/usr/bin/env python3
"""
直接测试EMA递推逻辑
"""
import numpy as np


def manual_ema(close_arr, period):
    """手动计算EMA"""
    alpha = 2.0 / (period + 1)
    ema = np.zeros(len(close_arr))
    ema[0] = close_arr[0]
    for i in range(1, len(close_arr)):
        ema[i] = alpha * close_arr[i] + (1 - alpha) * ema[i-1]
    return ema


# 5月19日到5月22日的收盘价
close_warmup = np.array([7.74])  # 5月19日
close_520 = 7.63  # 5月20日
close_521 = 7.47  # 5月21日
close_522 = 7.5   # 5月22日

# 1. 计算5月19日的EMA12（从历史数据）
# 假设历史数据够长
historical = np.array([8.95, 8.77, 8.66, 8.57, 8.5, 8.51, 8.37, 8.22, 7.82, 7.74])
ema_519 = manual_ema(historical, 12)[-1]
print(f"5月19日EMA12: {ema_519}")

# 2. 增量计算5月20日的EMA12
alpha = 2.0 / (12 + 1)
ema_520 = alpha * close_520 + (1 - alpha) * ema_519
print(f"5月20日EMA12: {ema_520}")

# 3. 增量计算5月21日的EMA12
ema_521 = alpha * close_521 + (1 - alpha) * ema_520
print(f"5月21日EMA12: {ema_521}")

# 4. 增量计算5月22日的EMA12
ema_522 = alpha * close_522 + (1 - alpha) * ema_521
print(f"5月22日EMA12: {ema_522}")

# 5. 全量计算5月22日的EMA12
full_close = np.concatenate([historical, [close_520, close_521, close_522]])
ema_full_522 = manual_ema(full_close, 12)[-1]
print(f"\n全量计算5月22日EMA12: {ema_full_522}")

# 6. 对比
print(f"\n增量计算5月22日EMA12: {ema_522}")
print(f"全量计算5月22日EMA12: {ema_full_522}")
print(f"差异: {abs(ema_522 - ema_full_522)}")

# 7. 缓存的EMA12
cache_ema12 = 8.03173265035745
print(f"\n缓存EMA12: {cache_ema12}")
print(f"缓存 vs 全量差异: {abs(cache_ema12 - ema_full_522)}")
