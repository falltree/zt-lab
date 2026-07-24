#!/usr/bin/env python3
"""
从实际的因子缓存文件中读取真实数据
"""
import polars as pl
from pathlib import Path

DAILY_FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/daily")
MIN60_FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

ALL_FACTORS = [
    'pdi', 'mdi', 'adx',
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
    'rsi1', 'rsi2', 'rsi3',
    'k', 'd', 'j',
    'cci',
    'adtm',
    'vol', 'mavol5', 'mavol35',
    'mb', 'ub', 'lb', 'band_width', 'bb',
    'dif', 'dea', 'macd'
]

def load_daily_factor(symbol, year, month):
    path = DAILY_FACTOR_PATH / f"year={year}" / f"month={month:02d}" / "data.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    df = df.filter(df["symbol"] == symbol)
    if len(df) == 0:
        return None
    return df.to_dicts()[0]

def load_min60_factor(symbol, year, month):
    path = MIN60_FACTOR_PATH / f"year={year}" / f"month={month:02d}" / "data.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    df = df.filter(df["symbol"] == symbol)
    if len(df) == 0:
        return None
    return df.sort("datetime").to_dicts()

# 读取真实数据
print("【从实际因子缓存读取真实数据】")
print("=" * 80)

# 日线：601398 工商银行
print("\n📈 日线 - 601398 工商银行")
daily_data_2023 = load_daily_factor("601398", 2023, 1)
daily_data_2026 = load_daily_factor("601398", 2026, 1)

if daily_data_2023 and daily_data_2026:
    date1 = daily_data_2023['date'].strftime('%Y-%m-%d')
    date2 = daily_data_2026['date'].strftime('%Y-%m-%d')
    print(f"日期: {date1} | {date2}")
    print("-" * 60)
    print(f"{'因子':<10} {'2023-01':>15} {'2026-01':>15}")
    print("-" * 60)
    for f in ALL_FACTORS:
        v1 = daily_data_2023.get(f, 0)
        v2 = daily_data_2026.get(f, 0)
        if abs(v1) > 1000:
            print(f"{f:<10} {v1:>15,.0f} {v2:>15,.0f}")
        else:
            print(f"{f:<10} {v1:>15.4f} {v2:>15.4f}")
else:
    print("❌ 未找到数据")

# 60分钟：600519 贵州茅台
print("\n\n📈 60分钟 - 600519 贵州茅台")
min60_data_2026 = load_min60_factor("600519", 2026, 1)

if min60_data_2026:
    first_date = min60_data_2026[0]['datetime'].date()
    day_data = [d for d in min60_data_2026 if d['datetime'].date() == first_date]
    times = [d['datetime'].strftime('%H:%M') for d in day_data]
    
    print(f"日期: {first_date.strftime('%Y-%m-%d')}")
    print("-" * 75)
    print(f"{'因子':<10} {times[0]:>14} {times[1]:>14} {times[2]:>14} {times[3]:>14}")
    print("-" * 75)
    for f in ALL_FACTORS:
        row = f"{f:<10}"
        for d in day_data:
            v = d.get(f, 0)
            if abs(v) > 1000:
                row += f" {v:>14,.0f}"
            else:
                row += f" {v:>14.4f}"
        print(row)
else:
    print("❌ 未找到数据")

print(f"\n✅ 共{len(ALL_FACTORS)}个因子")
