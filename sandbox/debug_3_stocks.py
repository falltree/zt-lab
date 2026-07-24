#!/usr/bin/env python3
"""
单独测试那3只有问题的股票（600007, 600009, 600025）
"""
import os
import polars as pl
from pathlib import Path

TDX_MIN5_PATH = Path("/home/falltree/tdxraw/5min")
TDX_DAILY_PATH = Path("/home/falltree/tdxraw/daily")

def debug_single_stock(symbol):
    print(f"\n{'='*80}")
    print(f"DEBUG 股票: {symbol}")
    print(f"{'='*80}")
    
    # 找到5分钟文件
    min5_files = list(TDX_MIN5_PATH.glob(f"*{symbol}.txt"))
    if not min5_files:
        min5_files = list(TDX_MIN5_PATH.glob(f"*{symbol}*.txt"))
    if not min5_files:
        print(f"❌ 找不到5分钟文件")
        return
    min5_file = min5_files[0]
    
    # 找到日线文件
    daily_files = list(TDX_DAILY_PATH.glob(f"*{symbol}.txt"))
    if not daily_files:
        daily_files = list(TDX_DAILY_PATH.glob(f"*{symbol}*.txt"))
    if not daily_files:
        print(f"❌ 找不到日线文件")
        return
    daily_file = daily_files[0]
    
    print(f"✅ 5分钟文件: {min5_file.name}")
    print(f"✅ 日线文件: {daily_file.name}")
    
    # 读取5分钟数据
    with open(min5_file, 'r', encoding='gbk', errors='ignore') as f:
        min5_lines = f.readlines()
    min5_data_lines = min5_lines[2:]
    
    # 读取日线数据
    with open(daily_file, 'r', encoding='gbk', errors='ignore') as f:
        daily_lines = f.readlines()
    daily_data_lines = daily_lines[2:]
    
    # 找出2025-06-23附近的日期
    print(f"\n📅 查找2025-06-23附近的日期数据")
    
    # 先看日线
    print(f"\n📊 日线数据:")
    for line in daily_data_lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) < 7:
            continue
        date = parts[0]
        if '2025' in date:
            open_price = float(parts[1])
            high_price = float(parts[2])
            low_price = float(parts[3])
            close_price = float(parts[4])
            print(f"  {date} | O={open_price} H={high_price} L={low_price} C={close_price}")
    
    # 再看5分钟数据，找到2025-06-23
    print(f"\n📊 5分钟数据(2025-06-23):")
    datetimes = []
    opens = []
    highs = []
    lows = []
    closes = []
    volumes = []
    amounts = []
    
    for line in min5_data_lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) < 8:
            continue
        date_str = parts[0]
        if not date_str.startswith('2025'):
            continue
        time_str = parts[1].strip().zfill(4)
        try:
            full_datetime = f"{date_str} {time_str[:2]}:{time_str[2:4]}:00"
            open_p = float(parts[2])
            high_p = float(parts[3])
            low_p = float(parts[4])
            close_p = float(parts[5])
            
            datetimes.append(full_datetime)
            opens.append(open_p)
            highs.append(high_p)
            lows.append(low_p)
            closes.append(close_p)
            volumes.append(int(parts[6]))
            amounts.append(float(parts[7]))
            
            if '2025/06/23' in full_datetime:
                print(f"  {full_datetime} | O={open_p} H={high_p} L={low_p} C={close_p}")
        except:
            pass
    
    if len(datetimes) == 0:
        print(f"⚠️  没有找到2025年的5分钟数据")
        return
    
    # 用polars处理，看看group_by_dynamic到底产生了什么
    df = pl.DataFrame({
        "datetime": datetimes,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
        "amount": amounts
    })
    df = df.with_columns([
        pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
    ])
    df = df.sort("datetime")
    
    # 执行group_by_dynamic
    resampled = df.group_by_dynamic(
        "datetime",
        every="60m",
        start_by="datapoint"
    ).agg([
        pl.first("open").alias("open"),
        pl.max("high").alias("high"),
        pl.min("low").alias("low"),
        pl.last("close").alias("close"),
        pl.sum("volume").alias("volume"),
        pl.sum("amount").alias("amount")
    ])
    
    print(f"\n🔄 group_by_dynamic 后的60分钟数据(2025-06-23):")
    resampled = resampled.with_columns([
        pl.col("datetime").dt.date().alias("date")
    ])
    june23 = resampled.filter(pl.col("date") == pl.date(2025, 6, 23))
    for row in june23.iter_rows(named=True):
        dt_str = row["datetime"].strftime("%Y-%m-%d %H:%M:%S")
        print(f"  {dt_str} | O={row['open']} H={row['high']} L={row['low']} C={row['close']}")
    
    # 计算这天的O H L C
    if len(june23) > 0:
        our_open = june23["open"][0]
        our_high = june23["high"].max()
        our_low = june23["low"].min()
        our_close = june23["close"][-1]
        
        # 找日线这天的数据
        daily_open = None
        daily_high = None
        daily_low = None
        daily_close = None
        
        for line in daily_data_lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 7:
                continue
            date = parts[0]
            if date == '2025/06/23':
                daily_open = float(parts[1])
                daily_high = float(parts[2])
                daily_low = float(parts[3])
                daily_close = float(parts[4])
                break
        
        print(f"\n📋 2025-06-23 对比:")
        print(f"  日线: O={daily_open} H={daily_high} L={daily_low} C={daily_close}")
        print(f"  60分钟聚合: O={our_open} H={our_high} L={our_low} C={our_close}")
        
        if daily_open is not None:
            print(f"  差异: O={daily_open - our_open} H={daily_high - our_high} L={daily_low - our_low} C={daily_close - our_close}")

if __name__ == "__main__":
    for symbol in ['600007', '600009', '600025']:
        debug_single_stock(symbol)
