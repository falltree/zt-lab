import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

import glob
import polars as pl

# 模拟处理函数但添加详细日志
def debug_process_min60_batch(txt_files):
    os.environ['POLARS_MAX_THREADS'] = '1'
    
    all_dfs = []
    processed = []
    skipped_empty = []
    skipped_no_data = []
    skipped_error = []
    
    for txt_file in txt_files:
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
                skipped_empty.append(symbol)
                continue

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
                    except Exception as e:
                        continue

            if not datetimes:
                skipped_no_data.append(symbol)
                continue

            df = pl.DataFrame({
                "datetime": datetimes,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
                "amount": amounts,
                "symbol": [symbol] * len(datetimes)
            })

            df = df.with_columns([
                pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
            ])

            all_dfs.append(df)
            processed.append(symbol)

        except Exception as e:
            skipped_error.append((symbol, str(e)))
            continue
    
    return {
        'processed': processed,
        'skipped_empty': skipped_empty,
        'skipped_no_data': skipped_no_data,
        'skipped_error': skipped_error,
        'dfs': all_dfs
    }

# 使用真实数据测试
tdx_path = "/home/falltree/tdxraw/5min"

# 获取测试文件（取前20个）
txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))[:20]
print(f"📁 待处理文件数: {len(txt_files)}")

result = debug_process_min60_batch(txt_files)

print(f"\n{'='*60}")
print(f"✅ 成功处理: {len(result['processed'])} 只")
if result['processed']:
    print(f"   {', '.join(result['processed'])}")

print(f"\n❌ 跳过 - 空数据: {len(result['skipped_empty'])} 只")
if result['skipped_empty']:
    print(f"   {', '.join(result['skipped_empty'])}")

print(f"\n❌ 跳过 - 无有效数据: {len(result['skipped_no_data'])} 只")
if result['skipped_no_data']:
    print(f"   {', '.join(result['skipped_no_data'])}")

print(f"\n❌ 跳过 - 错误: {len(result['skipped_error'])} 只")
if result['skipped_error']:
    for symbol, error in result['skipped_error']:
        print(f"   {symbol}: {error}")

if result['dfs']:
    total_rows = sum(len(df) for df in result['dfs'])
    print(f"\n📊 总记录数: {total_rows}")
