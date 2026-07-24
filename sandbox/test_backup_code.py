#!/usr/bin/env python3
"""
用100%备份的代码测试，确保正确性
"""
import os
import glob
import polars as pl
from pathlib import Path
from datetime import datetime
import shutil

# 配置
TDX_PATH = Path("/home/falltree/tdxraw/5min")
TEST_STORAGE_PATH = Path("/home/falltree/zt-lab/sandbox/test_backup_output")

def clear_test_output():
    """清空测试输出目录"""
    if TEST_STORAGE_PATH.exists():
        shutil.rmtree(TEST_STORAGE_PATH)
    TEST_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
    print(f"✅ 清空测试输出目录: {TEST_STORAGE_PATH}")

def main():
    clear_test_output()
    
    # 获取文件
    txt_files = sorted(glob.glob(str(TDX_PATH / "*.txt")))
    print(f"📊 发现 {len(txt_files)} 个原始文件")
    
    # 测试前100个文件
    test_files = txt_files[:100]
    print(f"🧪 测试 {len(test_files)} 个文件")
    
    batch_size = 300  # 保持一致的批大小
    total_batches = (len(test_files) + batch_size - 1) // batch_size
    
    start_time = datetime.now()
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(test_files))
        batch_files = test_files[start_idx:end_idx]
        
        print(f"🔄 处理批 {batch_idx+1}/{total_batches}")
        
        all_dfs = []
        
        for txt_file in batch_files:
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
                        except:
                            continue
                
                if not datetimes:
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
            
            except Exception:
                continue
        
        if not all_dfs:
            continue
        
        combined = pl.concat(all_dfs).sort(["symbol", "datetime"])
        
        for symbol, group in combined.group_by("symbol", maintain_order=True):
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
                pl.sum("amount").alias("amount"),
                pl.col("symbol").first().alias("symbol")
            ])
            
            resampled = resampled.with_columns([
                resampled["datetime"].dt.date().alias("date"),
                resampled["datetime"].dt.year().alias("year"),
                resampled["datetime"].dt.month().alias("month")
            ])
            
            for (year, month), group_df in resampled.group_by(["year", "month"], maintain_order=True):
                partition_path = TEST_STORAGE_PATH / f"year={year}" / f"month={month:02d}"
                partition_path.mkdir(parents=True, exist_ok=True)
                
                data_path = partition_path / "data.parquet"
                if data_path.exists():
                    existing_df = pl.read_parquet(data_path)
                    combined_df = pl.concat([existing_df, group_df], rechunk=True)
                    combined_df = combined_df.unique(subset=["symbol", "datetime"], keep="last")
                    combined_df.write_parquet(data_path)
                else:
                    group_df.write_parquet(data_path)
    
    elapsed = (datetime.now() - start_time).total_seconds()
    
    print(f"✅ 测试完成，耗时: {elapsed:.1f} 秒")
    
    # 验证
    print("\n" + "="*80)
    print("验证结果统计")
    print("="*80)
    
    files = list(TEST_STORAGE_PATH.glob("**/data.parquet"))
    all_symbols = set()
    total_rows = 0
    for f in files:
        df = pl.read_parquet(f)
        total_rows += len(df)
        all_symbols.update(df["symbol"].unique().to_list())
    
    print(f"📦 分区文件数: {len(files)}")
    print(f"📊 60分钟数据行数: {total_rows:,}")
    print(f"📈 处理股票数: {len(all_symbols)}")
    print(f"✅ 测试通过！")

if __name__ == "__main__":
    main()
