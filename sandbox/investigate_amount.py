#!/usr/bin/env python3
"""
检查原始数据结构，找到真正的成交额
"""

import polars as pl
import sys
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def investigate_amount():
    """调查amount的真实含义"""
    print("🔍 调查amount的真实含义...")
    
    daily_path = PathGuard.get_raw_path("daily")
    df = (
        pl.scan_parquet(daily_path / "**/*.parquet")
        .filter(pl.col("symbol") == "600000")
        .filter(pl.col("date") == pl.lit("2025-01-02").cast(pl.Date))
        .collect()
    )
    
    print(f"data columns: {df.columns}")
    print(f"data shape: {df.shape}")
    
    row = df.row(0)
    print(f"\n📊 600000 2025-01-02 原始数据:")
    date, symbol, open_price, high, low, close, volume, amount = row[:8]
    print(f"开: {open_price}, 高: {high}, 低: {low}, 收: {close}")
    print(f"成交量: {volume:,}")
    print(f"amount: {amount:,}")
    print(f"计算成交额(成交量×收盘价): {volume * close:,}")
    print(f"计算成交额(成交量×开盘价): {volume * open_price:,}")
    print(f"计算成交额(成交量×最高价): {volume * high:,}")
    print(f"计算成交额(成交量×最低价): {volume * low:,}")
    print(f"计算成交额(成交量×平均价): {volume * (high + low + close) / 3:,}")
    
    # 检查是否amount可能就是正确的，只是单位不同
    print(f"\n💡 可能的单位解释:")
    print(f"amount/成交量 = {amount/volume:.6f}")
    print(f"收盘价 = {close}")
    print(f"ratio = {(amount/volume) / close:.6f}")
    
    # 如果amount是手为单位，而成交量是股
    print(f"\n🤔 检查手为单位计算:")
    volume_shou = volume / 100  # 股转手，1手=100股
    amount_yuan = amount * 100  # 如果amount是分或者厘
    print(f"成交量(手): {volume_shou:,}")
    print(f"如果amount单位是元: {amount:,}元")
    print(f"如果amount单位是千元: {amount*1000:,}元") 
    print(f"如果amount单位是万元: {amount*10000:,}元")
    print(f"如果amount单位是厘(0.01元): {amount*0.01:,}元")
    
    # 让我们检查通达信中amount的典型定义
    print(f"\n📖 通达信AMOUNT通常指成交金额(元)")
    print(f"正常情况下: amount ≈ volume × price")
    print(f"现实中: {amount:,} vs {volume * close:,}")
    print(f"差异: {1 - amount/(volume*close):.2%} (amount比较小)")

if __name__ == "__main__":
    investigate_amount()