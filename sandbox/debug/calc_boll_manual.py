#!/usr/bin/env python3
"""
使用通达信原始数据计算布林带
"""
import numpy as np

# 2023年1月3日之前的20个交易日收盘价（从通达信原始文件读取）
close_prices_2023 = [
    3.19, 3.18, 3.24, 3.25, 3.23, 3.24, 3.24, 3.21, 3.24, 3.23,
    3.20, 3.23, 3.20, 3.17, 3.19, 3.21, 3.19, 3.20, 3.24, 3.25  # 2023/01/03
]

# 计算布林带（使用样本标准差，ddof=1）
mean_2023 = np.mean(close_prices_2023)
std_2023 = np.std(close_prices_2023, ddof=1)

print("【2023年1月3日布林带计算】")
print(f"样本均值: {mean_2023:.4f}")
print(f"样本标准差: {std_2023:.4f}")
print(f"中轨 (MB): {mean_2023:.4f}")
print(f"上轨 (UB): {mean_2023 + 2*std_2023:.4f}")
print(f"下轨 (LB): {mean_2023 - 2*std_2023:.4f}")
print(f"\n用户提供的通达信数据:")
print(f"中轨 (MB): 3.06")
print(f"上轨 (UB): 3.11")
print(f"下轨 (LB): 3.00")
print(f"\n差异:")
print(f"MB差异: {mean_2023 - 3.06:.4f}")
print(f"UB差异: {(mean_2023 + 2*std_2023) - 3.11:.4f}")
print(f"LB差异: {(mean_2023 - 2*std_2023) - 3.00:.4f}")
