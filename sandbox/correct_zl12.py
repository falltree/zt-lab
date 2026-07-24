#!/usr/bin/env python3
"""
校正ZL12计算 - 修正amount单位
"""

import polars as pl
import numpy as np
import sys
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def corrected_zl12():
    """校正ZL12计算"""
    print("🔧 校正ZL12计算 - 修正amount单位...")
    
    # 读取600000数据
    daily_path = PathGuard.get_raw_path("daily")
    df = (
        pl.scan_parquet(daily_path / "**/*.parquet")
        .filter(pl.col("symbol") == "600000")
        .filter(pl.col("date") >= pl.lit("2023-01-02").cast(pl.Date))
        .filter(pl.col("date") <= pl.lit("2025-01-02").cast(pl.Date))
        .collect()
    )
    df = df.sort("date")
    
    print(f"读取了 {len(df)} 天数据，从 {df['date'][0]} 到 {df['date'][-1]}")
    
    # 转换为numpy数组计算
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    open_arr = df['open'].to_numpy()
    amount_arr = df['amount'].to_numpy()
    
    # 尝试不同的amount校正方法
    print("\n🧪 测试不同的amount校正方法:")
    
    # 方法1: amount * 100 (从数据看出100倍)
    corrected_amount_100x = amount_arr * 100
    
    # 方法2: 使用成交量和平均价格重新计算
    # 成交额校正 = 成交量 × (开盘+收盘)/2
    corrected_amount_calc = amount_arr * (open_arr + close_arr) / (2 * 0.1) # 粗略校正
    
    n = len(close_arr)
    
    for method_name, corrected_amount in [
        ("原版amount", amount_arr),
        ("amount * 100", corrected_amount_100x),
        ("基于价格校正", corrected_amount_calc)
    ]:
        print(f"\n📊 {method_name}:")
        
        # 计算DT
        dt_arr = np.zeros(n)
        
        for i in range(n):
            high_val = high_arr[i]
            low_val = low_arr[i]
            close_val = close_arr[i]
            open_val = open_arr[i]
            amount_val = corrected_amount[i]
            
            # 通达信公式计算
            if high_val == low_val:
                qj0 = amount_val / 4.0
            else:
                qj0 = amount_val / (high_val - low_val)
            
            jj = (high_val + low_val + close_val) / 3.0
            buy1 = qj0 * (min(open_val, close_val) - low_val)
            buy2 = qj0 * (jj - min(close_val, open_val))
            sell1 = qj0 * (max(close_val, open_val) - jj)
            sell2 = qj0 * (high_val - max(open_val, close_val))
            
            dt_arr[i] = ((buy1 + buy2) - (sell1 + sell2)) / 10000.0
        
        # 计算ZL12
        zl12_arr = np.zeros(n)
        zl12_arr[:] = np.nan
        
        for i in range(249, n):
            sum_val = 0.0
            for j in range(250):
                val = dt_arr[i - 249 + j]
                sum_val += val
            zl12_arr[i] = sum_val
        
        last_idx = n - 1
        if not np.isnan(zl12_arr[last_idx]):
            print(f"  ZL12 = {zl12_arr[last_idx]:.2f}")
            print(f"  与期望值191249.88的差距: {zl12_arr[last_idx] - 191249.88:.2f}")
            print(f"  误差百分比: {(zl12_arr[last_idx] / 191249.88 - 1) * 100:.2f}%")
            
            # 检查DT数值范围是否合理
            dt_abs_max = np.max(np.abs(dt_arr))
            dt_abs_mean = np.mean(np.abs(dt_arr))
            print(f"  DT最大绝对值: {dt_abs_max:.1f}")
            print(f"  DT平均绝对值: {dt_abs_mean:.1f}")
        else:
            print("  ZL12 = NaN (计算失败)")
    
    # 尝试最可能的正确方法：基于成交量和价格
    print(f"\n🎯 尝试精确校正amount:")
    # 成交额应该大约等于：成交量 × 平均价格
    # 平均价格可以用 (最高+最低+开盘+收盘)/4 或其他组合
    
    corrected_amount_precise = df['volume'] * df['close']  # 使用收盘价估算
    
    dt_arr = np.zeros(n)
    
    for i in range(n):
        high_val = high_arr[i]
        low_val = low_arr[i]
        close_val = close_arr[i]
        open_val = open_arr[i]
        amount_val = corrected_amount_precise[i]
        
        if high_val == low_val:
            qj0 = amount_val / 4.0
        else:
            qj0 = amount_val / (high_val - low_val)
        
        jj = (high_val + low_val + close_val) / 3.0
        buy1 = qj0 * (min(open_val, close_val) - low_val)
        buy2 = qj0 * (jj - min(close_val, open_val))
        sell1 = qj0 * (max(close_val, open_val) - jj)
        sell2 = qj0 * (high_val - max(open_val, close_val))
        
        dt_arr[i] = ((buy1 + buy2) - (sell1 + sell2)) / 10000.0
    
    # 计算ZL12
    zl12_arr = np.zeros(n)
    zl12_arr[:] = np.nan
    
    for i in range(249, n):
        sum_val = 0.0
        for j in range(250):
            val = dt_arr[i - 249 + j]
            sum_val += val
        zl12_arr[i] = sum_val
    
    last_idx = n - 1
    if not np.isnan(zl12_arr[last_idx]):
        print(f"✅ 成交额=成交量×收盘价的方法:")
        print(f"  ZL12 = {zl12_arr[last_idx]:.2f}")
        print(f"  与期望值191249.88的差距: {zl12_arr[last_idx] - 191249.88:.2f}")
        print(f"  误差百分比: {(zl12_arr[last_idx] / 191249.88 - 1) * 100:.2f}%")

if __name__ == "__main__":
    corrected_zl12()