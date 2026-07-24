#!/usr/bin/env python3
"""
调试ZL12计算，对比通达信公式 - 扩展数据范围
"""

import polars as pl
import numpy as np
import sys
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def debug_zl12_full():
    """调试ZL12计算，对比通达信公式 - 扩展数据范围"""
    print("🔍 调试ZL12计算，对比通达信公式...")
    
    # 读取600000数据 - 扩展范围确保有250天数据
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
    
    # 按通达信公式计算DT
    n = len(close_arr)
    dt_arr = np.zeros(n)
    
    for i in range(n):
        high_val = high_arr[i]
        low_val = low_arr[i]
        close_val = close_arr[i]
        open_val = open_arr[i]
        amount_val = amount_arr[i]
        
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
    
    # 计算ZL12 (SUM(DT,250))
    zl12_arr = np.zeros(n)
    zl12_arr[:] = np.nan
    
    for i in range(249, n):  # 250日窗口从索引249开始
        sum_val = 0.0
        for j in range(250):
            val = dt_arr[i - 249 + j]  # i - n + 1 + j, 这里n=250
            sum_val += val
        zl12_arr[i] = sum_val
    
    # 查看最后一天(2025-01-02)的计算过程
    last_idx = n - 1
    
    print(f"\n📅 2025-01-02 的计算详情:")
    print(f"收盘价: {close_arr[last_idx]:.2f}")
    print(f"开盘价: {open_arr[last_idx]:.2f}")
    print(f"最高价: {high_arr[last_idx]:.2f}")
    print(f"最低价: {low_arr[last_idx]:.2f}")
    print(f"成交额: {amount_arr[last_idx]:.2f}")
    
    print(f"\n🔢 DT计算过程:")
    if high_arr[last_idx] != low_arr[last_idx]:
        qj0 = amount_arr[last_idx] / (high_arr[last_idx] - low_arr[last_idx])
        print(f"QJ0 = AMOUNT/(H-L) = {amount_arr[last_idx]:.2f}/({high_arr[last_idx]:.2f}-{low_arr[last_idx]:.2f}) = {qj0:.2f}")
        
        jj = (high_arr[last_idx] + low_arr[last_idx] + close_arr[last_idx]) / 3.0
        print(f"JJ = (H+L+C)/3 = ({high_arr[last_idx]:.2f}+{low_arr[last_idx]:.2f}+{close_arr[last_idx]:.2f})/3 = {jj:.2f}")
        
        buy1 = qj0 * (min(open_arr[last_idx], close_arr[last_idx]) - low_arr[last_idx])
        buy2 = qj0 * (jj - min(close_arr[last_idx], open_arr[last_idx]))
        sell1 = qj0 * (max(close_arr[last_idx], open_arr[last_idx]) - jj)
        sell2 = qj0 * (high_arr[last_idx] - max(open_arr[last_idx], close_arr[last_idx]))
        
        print(f"买1 = QJ0 * (MIN(O,C)-L) = {qj0:.2f} * ({min(open_arr[last_idx], close_arr[last_idx]):.2f}-{low_arr[last_idx]:.2f}) = {buy1:.2f}")
        print(f"买2 = QJ0 * (JJ-MIN(C,O)) = {qj0:.2f} * ({jj:.2f}-{min(close_arr[last_idx], open_arr[last_idx]):.2f}) = {buy2:.2f}")
        print(f"卖1 = QJ0 * (MAX(C,O)-JJ) = {qj0:.2f} * ({max(close_arr[last_idx], open_arr[last_idx]):.2f}-{jj:.2f}) = {sell1:.2f}")
        print(f"卖2 = QJ0 * (H-MAX(O,C)) = {qj0:.2f} * ({high_arr[last_idx]:.2f}-{max(open_arr[last_idx], close_arr[last_idx]):.2f}) = {sell2:.2f}")
        
        dt = ((buy1 + buy2) - (sell1 + sell2)) / 10000.0
        print(f"\nDT = ((买1+买2)-(卖1+卖2))/10000 = (({buy1:.2f}+{buy2:.2f})-({sell1:.2f}+{sell2:.2f}))/10000 = {dt:.4f}")
    
    print(f"\n📊 ZL12计算结果:")
    print(f"最后一天DT值: {dt_arr[last_idx]:.4f}")
    print(f"ZL12值: {zl12_arr[last_idx]:.4f}")
    print(f"期望ZL12值: ~191249.88")
    if not np.isnan(zl12_arr[last_idx]):
        print(f"误差: {zl12_arr[last_idx] - 191249.88:.2f}")
        print(f"误差百分比: {(zl12_arr[last_idx] / 191249.88 - 1) * 100:.2f}%")
    
    # 检查最近10天的DT和ZL12变化
    print(f"\n📈 最近10天的DT和ZL12变化:")
    for i in range(max(0, n-10), n):
        zl12_val = zl12_arr[i] if not np.isnan(zl12_arr[i]) else 0
        print(f"  {df['date'][i]}: DT={dt_arr[i]:8.1f}, ZL12={zl12_val:12.2f}")

if __name__ == "__main__":
    debug_zl12_full()