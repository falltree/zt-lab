import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

import glob
import polars as pl
import os

# 复制_process_min60_batch函数并添加详细日志
def debug_process_min60_batch(txt_files, tmpdir, batch_id):
    os.environ['POLARS_MAX_THREADS'] = '1'
    
    all_dfs = []
    processed = []
    skipped_empty_data = []
    skipped_no_datetime = []
    skipped_error = []
    
    print(f"  开始处理批次 {batch_id}，共 {len(txt_files)} 个文件")
    
    for idx, txt_file in enumerate(txt_files):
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
                skipped_empty_data.append(symbol)
                print(f"    [{idx+1}/{len(txt_files)}] {symbol}: 跳过（空数据）")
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
                skipped_no_datetime.append(symbol)
                print(f"    [{idx+1}/{len(txt_files)}] {symbol}: 跳过（无有效时间数据）")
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
            print(f"    [{idx+1}/{len(txt_files)}] {symbol}: 成功处理 ({len(df)}条记录)")

        except Exception as e:
            skipped_error.append((symbol, str(e)))
            print(f"    [{idx+1}/{len(txt_files)}] {symbol}: 错误 - {e}")
            continue
    
    print(f"\n  处理结果:")
    print(f"    成功: {len(processed)}")
    print(f"    跳过(空数据): {len(skipped_empty_data)}")
    print(f"    跳过(无时间): {len(skipped_no_datetime)}")
    print(f"    错误: {len(skipped_error)}")
    
    if processed:
        print(f"    成功列表: {', '.join(processed)}")
    
    if not all_dfs:
        print("    ❌ all_dfs为空，返回")
        return
    
    print(f"\n  合并DataFrames...")
    combined = pl.concat(all_dfs).sort(["symbol", "datetime"])
    print(f"    combined形状: {combined.shape}")
    print(f"    unique symbols: {combined['symbol'].unique().to_list()}")
    
    from pathlib import Path
    
    print(f"\n  写入临时文件...")
    for symbol, group in combined.group_by("symbol", maintain_order=True):
        print(f"    处理股票: {symbol}")
        group = group.sort("datetime")

        resampled = group.group_by_dynamic(
            "datetime",
            every="60m",
            start_by="datapoint"
        ).agg([
            pl.first("open").alias("open"),
            pl.max("high").alias("high"),
            pl.min("low").alias("low"),
            pl.last("close").alias("close"),
            pl.sum("volume").alias("volume"),
            (pl.sum("amount") / 10000.0).alias("amount"),
            pl.col("symbol").first().alias("symbol")
        ])

        resampled = resampled.with_columns([
            resampled["datetime"].dt.date().alias("date"),
            resampled["datetime"].dt.year().alias("year"),
            resampled["datetime"].dt.month().alias("month")
        ])

        for (year, month), group_df in resampled.group_by(["year", "month"], maintain_order=True):
            partition_path = Path(tmpdir) / f"year={year}" / f"month={month:02d}"
            partition_path.mkdir(parents=True, exist_ok=True)

            data_path = partition_path / f"data_{batch_id}.parquet"
            group_df.write_parquet(data_path)
            #print(f"      写入: year={year}/month={month:02d}/data_{batch_id}.parquet ({len(group_df)}条)")

# 使用真实数据测试
tdx_path = "/home/falltree/tdxraw/5min"

# 获取测试文件（取前5个）
txt_files = sorted(glob.glob(os.path.join(tdx_path, "*.txt")))[:5]
print(f"📁 待处理文件数: {len(txt_files)}")
for f in txt_files:
    basename = os.path.basename(f)
    print(f"   {basename}")

import tempfile
with tempfile.TemporaryDirectory() as tmpdir:
    print(f"\n🔄 使用临时目录: {tmpdir}")
    debug_process_min60_batch(txt_files, tmpdir, 0)
    
    # 检查生成的临时文件
    temp_files = glob.glob(os.path.join(tmpdir, "year=*", "month=*", "data_0.parquet"))
    print(f"\n📦 生成的临时文件数: {len(temp_files)}")
    
    # 检查临时文件中的股票
    all_symbols = set()
    for tf in temp_files:
        df = pl.read_parquet(tf)
        all_symbols.update(df["symbol"].unique().to_list())
    print(f"📈 临时文件中的股票: {sorted(list(all_symbols))}")
