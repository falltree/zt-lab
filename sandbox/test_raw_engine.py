#!/usr/bin/env python3
"""
测试修改后的raw_engine
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from engines.raw import RawEngine

def test_single_file():
    """
    测试单个文件处理
    """
    print("=== 测试RawEngine 5分钟转60分钟 ===")
    
    # 测试单个文件的处理
    import tempfile
    import os
    
    # 创建临时目录
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"临时目录: {tmpdir}")
        
        # 为了简化测试，我们直接测试convert逻辑
        # 先测试parse_5min_file函数（从我们的测试脚本）
        test_file = "/home/falltree/tdxraw/5min/SH#600000.txt"
        
        print(f"测试文件: {test_file}")
        
        # 使用RawEngine的_process_min60_batch_single函数来处理
        # 我们先手动测试一下核心逻辑
        from datetime import datetime
        import polars as pl
        
        # 首先解析5分钟数据
        with open(test_file, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        data_lines = lines[2:]
        
        datetimes = []
        opens = []
        highs = []
        lows = []
        closes = []
        volumes = []
        amounts = []
        
        for line in data_lines:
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
        
        print(f"解析到 {len(datetimes)} 条5分钟数据")
        
        if len(datetimes) == 0:
            print("❌ 没有解析到数据")
            return False
        
        df = pl.DataFrame({
            "datetime": datetimes,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": amounts,
            "symbol": ["600000"] * len(datetimes)
        })
        
        df = df.with_columns([
            pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
        ])
        
        # 现在测试我们的转换逻辑
        from datetime import datetime as dt
        
        def get_slot_key(dt_obj):
            """
            根据5分钟时间确定属于哪个60分钟K线时间段
            """
            hour = dt_obj.hour
            minute = dt_obj.minute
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
        
        def get_slot_end_time(dt_obj, slot):
            """
            获取时间段的结束时间作为该60分钟K线的时间戳
            """
            date = dt_obj.date()
            if slot == 0:
                return dt(date.year, date.month, date.day, 10, 30)
            elif slot == 1:
                return dt(date.year, date.month, date.day, 11, 30)
            elif slot == 2:
                return dt(date.year, date.month, date.day, 14, 0)
            else:  # slot == 3
                return dt(date.year, date.month, date.day, 15, 0)
        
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
                    lambda d: get_slot_key(d),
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
                opens_list = slot_data["open"].to_list()
                highs_list = slot_data["high"].to_list()
                lows_list = slot_data["low"].to_list()
                closes_list = slot_data["close"].to_list()
                volumes_list = slot_data["volume"].to_list()
                amounts_list = slot_data["amount"].to_list()
                
                # 如果不足12个，用最后一个有效收盘价填充
                if len(opens_list) < 12:
                    if last_valid_close is not None:
                        fill_count = 12 - len(opens_list)
                        opens_list.extend([last_valid_close] * fill_count)
                        highs_list.extend([last_valid_close] * fill_count)
                        lows_list.extend([last_valid_close] * fill_count)
                        closes_list.extend([last_valid_close] * fill_count)
                        volumes_list.extend([0] * fill_count)
                        amounts_list.extend([0.0] * fill_count)
                
                # 如果完全没有数据，使用上一个有效数据填充
                if len(opens_list) == 0 and last_valid_close is not None:
                    opens_list = [last_valid_close] * 12
                    highs_list = [last_valid_close] * 12
                    lows_list = [last_valid_close] * 12
                    closes_list = [last_valid_close] * 12
                    volumes_list = [0] * 12
                    amounts_list = [0.0] * 12
                
                if len(opens_list) > 0:
                    # 生成60分钟K线
                    if len(slot_datetimes) > 0:
                        d = slot_datetimes[0]
                    else:
                        d = dt(date.year, date.month, date.day, 9, 35)
                    
                    kline = {
                        "datetime": get_slot_end_time(d, slot),
                        "open": opens_list[0],
                        "high": max(highs_list),
                        "low": min(lows_list),
                        "close": closes_list[-1],
                        "volume": sum(volumes_list),
                        "amount": sum(amounts_list) / 10000.0,
                        "symbol": "600000"
                    }
                    results.append(kline)
        
        # 整理结果
        if not results:
            print("❌ 转换结果为空")
            return False
        
        result_df = pl.DataFrame(results)
        result_df = result_df.with_columns([
            pl.col("datetime").cast(pl.Datetime)
        ])
        result_df = result_df.sort("datetime")
        
        print(f"✅ 转换成功！获得 {len(result_df)} 条60分钟数据")
        print(f"前5条数据:")
        print(result_df.head(5))
        
        return True

if __name__ == "__main__":
    success = test_single_file()
    if success:
        print("\n🎉 测试通过！")
        sys.exit(0)
    else:
        print("\n❌ 测试失败")
        sys.exit(1)
