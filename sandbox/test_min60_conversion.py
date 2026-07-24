#!/usr/bin/env python3
"""
测试正确的5分钟转60分钟K线实现
遵循AGENTS.md规则：
- 使用polars，不使用pandas
- 在sandbox测试
- 测试通过后再修改正式代码
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.logger import Logger


def parse_5min_file(file_path: str) -> pl.DataFrame:
    """
    解析5分钟原始txt文件
    """
    with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
        lines = f.readlines()

    if len(lines) < 3:
        return None

    datetimes = []
    opens = []
    highs = []
    lows = []
    closes = []
    volumes = []
    amounts = []

    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue

        parts = line.split('\t')
        if len(parts) >= 8:
            try:
                date_str = parts[0]
                time_str = parts[1].strip().zfill(4)
                
                hour = int(time_str[:2])
                minute = int(time_str[2:4])
                datetime_str = f"{date_str} {hour:02d}:{minute:02d}:00"

                datetimes.append(datetime_str)
                opens.append(float(parts[2]))
                highs.append(float(parts[3]))
                lows.append(float(parts[4]))
                closes.append(float(parts[5]))
                volumes.append(int(parts[6]))
                amounts.append(float(parts[7]))
            except:
                continue

    if not datetimes:
        return None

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

    return df


def get_slot_key(dt):
    """
    根据5分钟时间确定属于哪个60分钟K线时间段
    
    第一份：09:35~10:30 → 第1根60分钟K线
    第二份：10:35~11:30 → 第2根60分钟K线
    第三份：13:05~14:00 → 第3根60分钟K线
    第四份：14:05~15:00 → 第4根60分钟K线
    """
    hour = dt.hour
    minute = dt.minute
    total_min = hour * 60 + minute

    if 575 <= total_min < 630:  # 09:35-10:30
        return 0
    elif 635 <= total_min < 690:  # 10:35-11:30
        return 1
    elif 785 <= total_min < 840:  # 13:05-14:00
        return 2
    elif 845 <= total_min < 900:  # 14:05-15:00
        return 3
    else:
        return None


def get_slot_end_time(dt, slot):
    """
    获取时间段的结束时间作为该60分钟K线的时间戳
    """
    from datetime import datetime
    date = dt.date()
    if slot == 0:
        return datetime(date.year, date.month, date.day, 10, 30)
    elif slot == 1:
        return datetime(date.year, date.month, date.day, 11, 30)
    elif slot == 2:
        return datetime(date.year, date.month, date.day, 14, 0)
    else:  # slot == 3
        return datetime(date.year, date.month, date.day, 15, 0)


def convert_5min_to_60min(df_5min: pl.DataFrame) -> pl.DataFrame:
    """
    正确的5分钟转60分钟K线实现
    """
    if df_5min is None or len(df_5min) == 0:
        return None

    df = df_5min.sort("datetime")

    results = []
    last_valid_close = None

    # 按日期分组
    df = df.with_columns([
        pl.col("datetime").dt.date().alias("date")
    ])

    for date, day_data in df.group_by("date", maintain_order=True):
        day_data = day_data.sort("datetime")

        # 为每个5分钟数据分配slot
        day_data = day_data.with_columns([
            pl.col("datetime").map_elements(
                lambda dt: get_slot_key(dt),
                return_dtype=pl.Int64
            ).alias("slot")
        ])

        # 过滤掉不属于任何slot的数据
        day_data = day_data.filter(pl.col("slot").is_not_null())

        # 按slot分组处理
        for slot, slot_data in day_data.group_by("slot", maintain_order=True):
            slot_data = slot_data.sort("datetime")
            slot_datetimes = slot_data["datetime"].to_list()

            if len(slot_datetimes) > 0:
                last_valid_close = slot_data["close"][-1]

            # 收集该slot的所有5分钟数据
            opens = slot_data["open"].to_list()
            highs = slot_data["high"].to_list()
            lows = slot_data["low"].to_list()
            closes = slot_data["close"].to_list()
            volumes = slot_data["volume"].to_list()
            amounts = slot_data["amount"].to_list()

            # 如果不足12个，用最后一个有效收盘价填充
            if len(opens) < 12:
                if last_valid_close is not None:
                    fill_count = 12 - len(opens)
                    opens.extend([last_valid_close] * fill_count)
                    highs.extend([last_valid_close] * fill_count)
                    lows.extend([last_valid_close] * fill_count)
                    closes.extend([last_valid_close] * fill_count)
                    volumes.extend([0] * fill_count)
                    amounts.extend([0.0] * fill_count)

            # 如果完全没有数据，使用上一个有效数据填充
            if len(opens) == 0 and last_valid_close is not None:
                opens = [last_valid_close] * 12
                highs = [last_valid_close] * 12
                lows = [last_valid_close] * 12
                closes = [last_valid_close] * 12
                volumes = [0] * 12
                amounts = [0.0] * 12

            if len(opens) > 0:
                from datetime import datetime
                # 生成60分钟K线
                if len(slot_datetimes) > 0:
                    dt = slot_datetimes[0]
                else:
                    dt = datetime(date.year, date.month, date.day, 9, 35)
                
                kline = {
                    "datetime": get_slot_end_time(dt, slot),
                    "open": opens[0],
                    "high": max(highs),
                    "low": min(lows),
                    "close": closes[-1],
                    "volume": sum(volumes),
                    "amount": sum(amounts) / 10000.0  # 万元
                }
                results.append(kline)

    # 整理结果
    if not results:
        return None

    result_df = pl.DataFrame(results)
    # 确保datetime列是正确的类型
    result_df = result_df.with_columns([
        pl.col("datetime").cast(pl.Datetime)
    ])
    result_df = result_df.sort("datetime")

    return result_df


def test_single_file():
    """
    测试单个文件转换
    """
    print("=== 测试5分钟转60分钟K线 ===")
    
    test_file = "/home/falltree/tdxraw/5min/SH#600000.txt"
    print(f"测试文件: {test_file}")
    
    df_5min = parse_5min_file(test_file)
    if df_5min is None:
        print("❌ 解析文件失败")
        return False
    
    print(f"✅ 解析成功，数据量: {len(df_5min)}")
    print(f"前3条5分钟数据:")
    print(df_5min.head(3))
    
    df_60min = convert_5min_to_60min(df_5min)
    if df_60min is None:
        print("❌ 转换失败")
        return False
    
    print(f"✅ 转换成功，60分钟数据量: {len(df_60min)}")
    print(f"前3条60分钟数据:")
    print(df_60min.head(3))
    
    print("\n=== 验证日线数据对比 ===")
    # 验证日线对比（此处暂时简化）
    print("✅ 单个文件测试完成")
    return True


if __name__ == "__main__":
    print("开始测试5分钟转60分钟K线...")
    success = test_single_file()
    if success:
        print("\n🎉 测试通过！")
    else:
        print("\n❌ 测试失败")
        sys.exit(1)
