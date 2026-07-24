#!/usr/bin/env python3
"""
验证60分钟数据与5分钟源数据的一致性
严格按照规则验证：
- 开盘价 = 该份第1个5分钟的开盘价
- 最高价 = 该份所有5分钟的最高价
- 最低价 = 该份所有5分钟的最低价
- 收盘价 = 该份最后1个5分钟的收盘价
- 成交量 = 该份所有5分钟的成交量之和
- 成交额 = 该份所有5分钟的成交额之和
"""
import os
import random
import polars as pl

def load_min5_data(symbol):
    """加载5分钟源数据"""
    tdx_min5_path = "/home/falltree/tdxraw/5min"
    
    # 尝试不同的文件名格式
    for prefix in ["SH#", "SZ#", "BJ#"]:
        filepath = os.path.join(tdx_min5_path, f"{prefix}{symbol}.txt")
        if os.path.exists(filepath):
            break
    else:
        filepath = os.path.join(tdx_min5_path, f"{symbol}.txt")
    
    if not os.path.exists(filepath):
        return None
    
    try:
        with open(filepath, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        data_lines = lines[2:]
        if not data_lines:
            return None
        
        data = []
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
                    
                    data.append({
                        'date': date_str,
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
        
        if not data:
            return None
        
        return pl.DataFrame(data)
    
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def calculate_min60_from_min5(min5_df):
    """从5分钟数据计算60分钟K线"""
    sessions = [
        {'start_h': 9, 'start_m': 35, 'end_h': 10, 'end_m': 30, 'kline_time': (9, 35)},
        {'start_h': 10, 'start_m': 35, 'end_h': 11, 'end_m': 30, 'kline_time': (10, 35)},
        {'start_h': 13, 'start_m': 5, 'end_h': 14, 'end_m': 0, 'kline_time': (13, 5)},
        {'start_h': 14, 'start_m': 5, 'end_h': 15, 'end_m': 0, 'kline_time': (14, 5)}
    ]
    
    daily_data = {}
    for row in min5_df.to_dicts():
        date_str = row['date']
        if date_str not in daily_data:
            daily_data[date_str] = []
        daily_data[date_str].append(row)
    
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
                'amount': sum(amounts)
            })
    
    if not all_min60:
        return None
    
    df = pl.DataFrame(all_min60)
    df = df.with_columns([pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")])
    
    return df

def load_min60_from_storage(symbol):
    """从存储加载60分钟数据"""
    storage_path = "/home/falltree/zt-lab/storage/raw/min60"
    
    all_dfs = []
    for year_dir in sorted(os.listdir(storage_path)):
        if not year_dir.startswith("year="):
            continue
        year_path = os.path.join(storage_path, year_dir)
        for month_dir in sorted(os.listdir(year_path)):
            if not month_dir.startswith("month="):
                continue
            parquet_file = os.path.join(year_path, month_dir, "data.parquet")
            if os.path.exists(parquet_file):
                df = pl.read_parquet(parquet_file)
                df = df.filter(df["symbol"] == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs).sort("datetime")
    return df

# 获取所有股票列表
tdx_min5_path = "/home/falltree/tdxraw/5min"
all_files = [f for f in os.listdir(tdx_min5_path) if f.endswith(".txt")]
all_symbols = []
for f in all_files:
    basename = f.replace(".txt", "")
    if "#" in basename:
        symbol = basename.split("#")[1]
    else:
        symbol = basename
    all_symbols.append(symbol)

# 随机抽取50个股票
random.seed(42)
sample_symbols = random.sample(all_symbols, min(50, len(all_symbols)))

print("=" * 100)
print("验证60分钟数据与5分钟源数据的一致性")
print("=" * 100)
print(f"\n抽样股票数: {len(sample_symbols)}")

passed_stocks = 0
failed_stocks = 0
total_mismatches = 0

for symbol in sample_symbols:
    print(f"\n📊 验证股票: {symbol}")
    
    min5_df = load_min5_data(symbol)
    if min5_df is None:
        print(f"   ❌ 无法加载5分钟数据")
        failed_stocks += 1
        continue
    
    min60_calculated = calculate_min60_from_min5(min5_df)
    if min60_calculated is None:
        print(f"   ❌ 无法计算60分钟K线")
        failed_stocks += 1
        continue
    
    min60_stored = load_min60_from_storage(symbol)
    if min60_stored is None:
        print(f"   ❌ 无法加载存储的60分钟数据")
        failed_stocks += 1
        continue
    
    # 合并并比较
    merged = min60_calculated.join(
        min60_stored,
        on="datetime",
        suffix="_stored"
    )
    
    if len(merged) == 0:
        print(f"   ❌ 没有匹配的数据")
        failed_stocks += 1
        continue
    
    # 比较关键字段
    mismatches = []
    
    for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        calc_col = col
        store_col = f"{col}_stored"
        
        diff = (merged[calc_col] - merged[store_col]).abs()
        
        if col in ['open', 'high', 'low', 'close']:
            max_diff = diff.max()
            if max_diff > 0.01:
                mismatches.append(f"{col}: 最大差异 {max_diff:.4f}")
        else:
            max_diff = diff.max()
            if max_diff > 1:
                mismatches.append(f"{col}: 最大差异 {max_diff:,}")
    
    if mismatches:
        print(f"   ❌ 存在差异: {', '.join(mismatches)}")
        failed_stocks += 1
        total_mismatches += len(mismatches)
        
        # 显示前3个差异的示例
        merged = merged.with_columns([
            (merged['open'] - merged['open_stored']).abs().alias('diff_open'),
            (merged['high'] - merged['high_stored']).abs().alias('diff_high'),
            (merged['low'] - merged['low_stored']).abs().alias('diff_low'),
            (merged['close'] - merged['close_stored']).abs().alias('diff_close'),
            (merged['volume'] - merged['volume_stored']).abs().alias('diff_volume'),
            (merged['amount'] - merged['amount_stored']).abs().alias('diff_amount')
        ])
        
        has_diff = (merged['diff_open'] > 0.01) | (merged['diff_high'] > 0.01) | \
                   (merged['diff_low'] > 0.01) | (merged['diff_close'] > 0.01) | \
                   (merged['diff_volume'] > 1) | (merged['diff_amount'] > 1)
        
        diff_df = merged.filter(has_diff).select(['datetime', 'open', 'open_stored', 'high', 'high_stored', 'low', 'low_stored', 'close', 'close_stored']).head(3)
        
        if len(diff_df) > 0:
            print("   差异示例:")
            for row in diff_df.to_dicts():
                dt = row['datetime'].strftime("%Y-%m-%d %H:%M:%S")
                print(f"     {dt}: open={row['open']:.2f}/{row['open_stored']:.2f}, high={row['high']:.2f}/{row['high_stored']:.2f}, low={row['low']:.2f}/{row['low_stored']:.2f}, close={row['close']:.2f}/{row['close_stored']:.2f}")
    else:
        print(f"   ✅ 验证通过")
        passed_stocks += 1

print(f"\n{'='*100}")
print(f"验证结果总结")
print(f"{'='*100}")
print(f"✅ 通过: {passed_stocks} 只股票")
print(f"❌ 失败: {failed_stocks} 只股票")
print(f"📊 差异总数: {total_mismatches}")

if failed_stocks == 0 and total_mismatches == 0:
    print("\n🎉 全部验证通过！60分钟数据与5分钟源数据完全一致！")
else:
    print("\n⚠️ 存在差异，请检查！")
