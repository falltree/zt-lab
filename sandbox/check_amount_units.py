#!/usr/bin/env python3
"""
检查amount和成交量数据的单位问题
"""

import polars as pl
import sys
sys.path.append('/home/falltree/zt-lab')

from core.path_guard import PathGuard

def check_amount_units():
    """检查amount和成交量数据的单位问题"""
    print("🔍 检查amount和成交量数据的单位...")
    
    daily_path = PathGuard.get_raw_path("daily")
    df = (
        pl.scan_parquet(daily_path / "**/*.parquet")
        .filter(pl.col("symbol") == "600000")
        .filter(pl.col("date") >= pl.lit("2024-12-01").cast(pl.Date))
        .filter(pl.col("date") <= pl.lit("2025-01-02").cast(pl.Date))
        .collect()
    )
    df = df.sort("date")
    
    print(f"\n📊 600000最近几天数据:")
    for i in range(len(df)):
        row = df.row(i)
        print(f"日期: {row[0]}")
        print(f"  开盘: {row[2]:.2f}, 最高: {row[3]:.2f}, 最低: {row[4]:.2f}, 收盘: {row[5]:.2f}")
        print(f"  成交量: {row[6]:,.0f}股")
        print(f"  成交额: {row[7]:,.0f}")
        print(f"  计算均价: 成交额/成交量 = {row[7]/row[6]:.4f}")
        print(f"  实际均价: (O+H+L+C)/4 = {(row[2]+row[3]+row[4]+row[5])/4:.4f}")
        print()
    
    # 检查amount/volume的量级
    last_row = df.row(-1)
    volume = last_row[6]  # 成交量
    amount = last_row[7]  # 成交额
    avg_price = amount / volume
    
    print(f"🧮 成交额分析:")
    print(f"成交量: {volume:,.0f}股")
    print(f"成交额: {amount:,.0f}元")
    print(f"计算均价: {avg_price:.4f}元/股")
    print(f"收盘价: {last_row[5]:.4f}元/股")
    print(f"价格比例: {avg_price/last_row[5]:.2f}")
    
    # 如果amount是以万元为单位
    amount_wan = amount * 10000
    avg_price_wan = amount_wan / volume
    print(f"\n💰 如果amount是万元单位:")
    print(f"成交额: {amount_wan:,.0f}元")
    print(f"计算均价: {avg_price_wan:.4f}元/股")
    print(f"价格比例: {avg_price_wan/last_row[5]:.2f}")

if __name__ == "__main__":
    check_amount_units()