#!/usr/bin/env python3
"""
测试新的60分钟转换逻辑 - 验证5分钟转60分钟的正确性
"""
import polars as pl
from datetime import datetime
import os

def process_single_stock_min60(txt_file):
    """处理单个min60股票（worker函数）"""
    try:
        basename = os.path.basename(txt_file).replace(".txt", "")
        if "#" in basename:
            symbol = basename.split("#")[1]
        else:
            symbol = basename

        with open(txt_file, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        data_lines = lines[2:]
        if not data_lines:
            return None
        
        daily_data = {}
        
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
                    
                    if date_str not in daily_data:
                        daily_data[date_str] = []
                    
                    daily_data[date_str].append({
                        'hour': hour,
                        'minute': minute,
                        'open': float(parts[2]),
                        'high': float(parts[3]),
                        'low': float(parts[4]),
                        'close': float(parts[5]),
                        'volume': int(parts[6]),
                        'amount': float(parts[7])
                    })
                except:
                    continue
        
        if not daily_data:
            return None
        
        sessions = [
            {'start_h': 9, 'start_m': 35, 'end_h': 10, 'end_m': 30, 'kline_time': (9, 35)},
            {'start_h': 10, 'start_m': 35, 'end_h': 11, 'end_m': 30, 'kline_time': (10, 35)},
            {'start_h': 13, 'start_m': 5, 'end_h': 14, 'end_m': 0, 'kline_time': (13, 5)},
            {'start_h': 14, 'start_m': 5, 'end_h': 15, 'end_m': 0, 'kline_time': (14, 5)}
        ]
        
        all_min60 = []
        last_valid_close = None
        
        for date_str in sorted(daily_data.keys()):
            day_data = daily_data[date_str]
            
            for session in sessions:
                session_data = []
                
                for item in day_data:
                    h, m = item['hour'], item['minute']
                    
                    if h == session['start_h'] and m >= session['start_m']:
                        session_data.append(item)
                    elif h > session['start_h'] and h < session['end_h']:
                        session_data.append(item)
                    elif h == session['end_h'] and m <= session['end_m']:
                        session_data.append(item)
                
                if session_data:
                    last_valid_close = session_data[-1]['close']
                
                if not session_data:
                    if last_valid_close is None:
                        continue
                    session_data = [{
                        'hour': session['kline_time'][0],
                        'minute': session['kline_time'][1],
                        'open': last_valid_close,
                        'high': last_valid_close,
                        'low': last_valid_close,
                        'close': last_valid_close,
                        'volume': 0,
                        'amount': 0.0
                    }]
                else:
                    while len(session_data) < 12:
                        last_item = session_data[-1]
                        session_data.append({
                            'hour': last_item['hour'],
                            'minute': last_item['minute'],
                            'open': last_item['close'],
                            'high': last_item['close'],
                            'low': last_item['close'],
                            'close': last_item['close'],
                            'volume': 0,
                            'amount': 0.0
                        })
                
                kline_h, kline_m = session['kline_time']
                kline_datetime = f"{date_str} {kline_h:02d}:{kline_m:02d}:00"
                
                opens = [d['open'] for d in session_data]
                highs = [d['high'] for d in session_data]
                lows = [d['low'] for d in session_data]
                closes = [d['close'] for d in session_data]
                volumes = [d['volume'] for d in session_data]
                amounts = [d['amount'] for d in session_data]
                
                all_min60.append({
                    'datetime': kline_datetime,
                    'open': opens[0],
                    'high': max(highs),
                    'low': min(lows),
                    'close': closes[-1],
                    'volume': sum(volumes),
                    'amount': sum(amounts),
                    'symbol': symbol
                })
        
        if not all_min60:
            return None
        
        df = pl.DataFrame(all_min60)
        
        df = df.with_columns([
            pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
        ])
        
        df = df.with_columns([
            df["datetime"].dt.year().alias("year"),
            df["datetime"].dt.month().alias("month")
        ])
        
        return df
    
    except Exception as e:
        print(f"Error processing {txt_file}: {e}")
        return None

# 测试单个股票
tdx_min5_path = "/home/falltree/tdxraw/5min"
test_file = os.path.join(tdx_min5_path, "SH#600000.txt")

print("=" * 100)
print("测试新的60分钟转换逻辑")
print("=" * 100)
print(f"\n测试文件: {test_file}")

if os.path.exists(test_file):
    result = process_single_stock_min60(test_file)
    if result is not None:
        print(f"\n处理成功！生成了 {len(result)} 条60分钟K线")
        
        # 查看某一天的数据
        sample_day = result.filter(result["datetime"].dt.date() == pl.date(2026, 4, 10))
        
        print(f"\n📅 2026年4月10日的60分钟K线 ({len(sample_day)}根):")
        print("-" * 90)
        print(f"{'时间':<18s} {'开盘':>10s} {'最高':>10s} {'最低':>10s} {'收盘':>10s} {'成交量':>12s} {'成交额':>12s}")
        print("-" * 90)
        
        for row in sample_day.sort("datetime").to_dicts():
            dt = row["datetime"]
            time_str = dt.strftime("%Y-%m-%d %H:%M:%S")
            print(f"{time_str:<18s} {row['open']:>10.2f} {row['high']:>10.2f} {row['low']:>10.2f} {row['close']:>10.2f} {row['volume']:>12,.0f} {row['amount']:>12,.2f}")
        
        # 验证时间点
        unique_times = result["datetime"].dt.time().unique().sort()
        print(f"\n🔍 唯一时间点:")
        for t in unique_times:
            print(f"   {t}")
        
        print(f"\n✅ 验证: 每天应该只有4根K线，时间点应该是: 09:35, 10:35, 13:05, 14:05")
        
    else:
        print("❌ 处理失败")
else:
    print("❌ 文件不存在")
