#!/usr/bin/env python3
"""
清晰展示全部33个因子数据表格
"""
import polars as pl
from pathlib import Path

DAILY_FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/daily")
MIN60_FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 全部33个因子列表
ALL_FACTORS = [
    'pdi', 'mdi', 'adx',           # DMI (3)
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',  # DXQR (6)
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12',    # ZLCC (5)
    'rsi1', 'rsi2', 'rsi3',       # RSI (3)
    'k', 'd', 'j',                # KDJ (3)
    'cci',                        # CCI (1)
    'adtm',                       # ADTM (1)
    'vol', 'mavol5', 'mavol35',   # VOL (3)
    'mb', 'ub', 'lb', 'band_width', 'bb',  # BOLL (5)
    'dif', 'dea', 'macd'          # MACD (3)
]

def load_daily_factor_data(symbol):
    all_dfs = []
    for year_dir in sorted(DAILY_FACTOR_PATH.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            f = month_dir / "data.parquet"
            if f.exists():
                df = pl.read_parquet(f)
                df = df.filter(df["symbol"] == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    if not all_dfs:
        return None
    return pl.concat(all_dfs).sort("date")

def load_min60_factor_data(symbol):
    all_dfs = []
    for year_dir in sorted(MIN60_FACTOR_PATH.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            f = month_dir / "data.parquet"
            if f.exists():
                df = pl.read_parquet(f)
                df = df.filter(df["symbol"] == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    if not all_dfs:
        return None
    return pl.concat(all_dfs).sort("datetime")

def get_first_trading_day_daily(df, year, month):
    filtered = df.filter(
        (df["date"].dt.year() == year) & 
        (df["date"].dt.month() == month)
    )
    if len(filtered) == 0:
        return None
    first_date = filtered["date"][0]
    return filtered.filter(filtered["date"] == first_date).to_dicts()[0]

def get_first_trading_day_min60(df, year, month):
    filtered = df.filter(
        (df["datetime"].dt.year() == year) & 
        (df["datetime"].dt.month() == month)
    )
    if len(filtered) == 0:
        return None
    first_date = filtered["datetime"][0].date()
    day_data = filtered.filter(filtered["datetime"].dt.date() == first_date)
    return day_data.sort("datetime").to_dicts()

# ==================== 日线数据 ====================
print("="*70)
print("【日线因子数据 - 33个因子】".center(68))
print("="*70)

# 上海股票：浦发银行 (600000)
print("\n📈 上海股票：600000 浦发银行")
sh_df = load_daily_factor_data("600000")
if sh_df is not None:
    data_2023 = get_first_trading_day_daily(sh_df, 2023, 1)
    data_2026 = get_first_trading_day_daily(sh_df, 2026, 1)
    
    print(f"\n日期：{data_2023['date'].strftime('%Y-%m-%d')} | {data_2026['date'].strftime('%Y-%m-%d')}")
    print("-"*70)
    print(f"{'因子':<10} {'2023-01':>18} {'2026-01':>18}")
    print("-"*70)
    for factor in ALL_FACTORS:
        val1 = data_2023.get(factor, 0)
        val2 = data_2026.get(factor, 0)
        if isinstance(val1, float) and abs(val1) > 1000:
            print(f"{factor:<10} {val1:>18,.0f} {val2:>18,.0f}")
        else:
            print(f"{factor:<10} {val1:>18.4f} {val2:>18.4f}")

# 深圳股票：平安银行 (000001)
print("\n\n📈 深圳股票：000001 平安银行")
sz_df = load_daily_factor_data("000001")
if sz_df is not None:
    data_2023 = get_first_trading_day_daily(sz_df, 2023, 1)
    data_2026 = get_first_trading_day_daily(sz_df, 2026, 1)
    
    print(f"\n日期：{data_2023['date'].strftime('%Y-%m-%d')} | {data_2026['date'].strftime('%Y-%m-%d')}")
    print("-"*70)
    print(f"{'因子':<10} {'2023-01':>18} {'2026-01':>18}")
    print("-"*70)
    for factor in ALL_FACTORS:
        val1 = data_2023.get(factor, 0)
        val2 = data_2026.get(factor, 0)
        if isinstance(val1, float) and abs(val1) > 1000:
            print(f"{factor:<10} {val1:>18,.0f} {val2:>18,.0f}")
        else:
            print(f"{factor:<10} {val1:>18.4f} {val2:>18.4f}")

# ==================== 60分钟数据 ====================
print("\n" + "="*90)
print("【60分钟因子数据 - 33个因子】".center(88))
print("="*90)

# 上海股票：招商银行 (600036)
print("\n📈 上海股票：600036 招商银行")
sh_min60_df = load_min60_factor_data("600036")
if sh_min60_df is not None:
    data_2025 = get_first_trading_day_min60(sh_min60_df, 2025, 1)
    data_2026 = get_first_trading_day_min60(sh_min60_df, 2026, 1)
    
    # 2025年1月
    print(f"\n--- 2025年1月 ({data_2025[0]['datetime'].strftime('%Y-%m-%d')}) ---")
    times = [k["datetime"].strftime("%H:%M") for k in data_2025]
    print("-"*90)
    print(f"{'因子':<10} {times[0]:>14} {times[1]:>14} {times[2]:>14} {times[3]:>14}")
    print("-"*90)
    for factor in ALL_FACTORS:
        row = f"{factor:<10}"
        for kline in data_2025:
            val = kline.get(factor, 0)
            if isinstance(val, float) and abs(val) > 1000:
                row += f" {val:>14,.0f}"
            else:
                row += f" {val:>14.4f}"
        print(row)
    
    # 2026年1月
    print(f"\n--- 2026年1月 ({data_2026[0]['datetime'].strftime('%Y-%m-%d')}) ---")
    times = [k["datetime"].strftime("%H:%M") for k in data_2026]
    print("-"*90)
    print(f"{'因子':<10} {times[0]:>14} {times[1]:>14} {times[2]:>14} {times[3]:>14}")
    print("-"*90)
    for factor in ALL_FACTORS:
        row = f"{factor:<10}"
        for kline in data_2026:
            val = kline.get(factor, 0)
            if isinstance(val, float) and abs(val) > 1000:
                row += f" {val:>14,.0f}"
            else:
                row += f" {val:>14.4f}"
        print(row)

# 深圳股票：万科A (000002)
print("\n\n📈 深圳股票：000002 万科A")
sz_min60_df = load_min60_factor_data("000002")
if sz_min60_df is not None:
    data_2025 = get_first_trading_day_min60(sz_min60_df, 2025, 1)
    data_2026 = get_first_trading_day_min60(sz_min60_df, 2026, 1)
    
    # 2025年1月
    print(f"\n--- 2025年1月 ({data_2025[0]['datetime'].strftime('%Y-%m-%d')}) ---")
    times = [k["datetime"].strftime("%H:%M") for k in data_2025]
    print("-"*90)
    print(f"{'因子':<10} {times[0]:>14} {times[1]:>14} {times[2]:>14} {times[3]:>14}")
    print("-"*90)
    for factor in ALL_FACTORS:
        row = f"{factor:<10}"
        for kline in data_2025:
            val = kline.get(factor, 0)
            if isinstance(val, float) and abs(val) > 1000:
                row += f" {val:>14,.0f}"
            else:
                row += f" {val:>14.4f}"
        print(row)
    
    # 2026年1月
    print(f"\n--- 2026年1月 ({data_2026[0]['datetime'].strftime('%Y-%m-%d')}) ---")
    times = [k["datetime"].strftime("%H:%M") for k in data_2026]
    print("-"*90)
    print(f"{'因子':<10} {times[0]:>14} {times[1]:>14} {times[2]:>14} {times[3]:>14}")
    print("-"*90)
    for factor in ALL_FACTORS:
        row = f"{factor:<10}"
        for kline in data_2026:
            val = kline.get(factor, 0)
            if isinstance(val, float) and abs(val) > 1000:
                row += f" {val:>14,.0f}"
            else:
                row += f" {val:>14.4f}"
        print(row)

print("\n" + "="*90)
print(f"{'总计: 33个因子全部显示完成':^88}")
print("="*90)
