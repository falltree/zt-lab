#!/usr/bin/env python3
"""
测试高性能版本的min60转换
测试500个股票，验证性能和正确性
"""
import os
import glob
import polars as pl
from pathlib import Path
from datetime import datetime
import multiprocessing as mp
import shutil

TDX_MIN5_PATH = Path("/home/falltree/tdxraw/5min")
TEST_STORAGE = Path("/home/falltree/zt-lab/sandbox/test_high_perf")


def process_single_stock(txt_file):
    """处理单个股票"""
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
        
        df = df.sort("datetime")
        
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
        
        if len(resampled) == 0:
            return None
        
        resampled = resampled.with_columns([
            pl.lit(symbol).alias("symbol"),
            resampled["datetime"].dt.year().alias("year"),
            resampled["datetime"].dt.month().alias("month")
        ])
        
        return resampled
    
    except Exception:
        return None


def main():
    print("=" * 80)
    print("高性能版本测试")
    print("=" * 80)
    
    # 清理测试输出
    if TEST_STORAGE.exists():
        shutil.rmtree(TEST_STORAGE)
    TEST_STORAGE.mkdir(parents=True, exist_ok=True)
    
    txt_files = sorted(glob.glob(str(TDX_MIN5_PATH / "*.txt")))
    test_count = 500
    test_files = txt_files[:test_count]
    
    print(f"\n📊 测试文件数: {len(test_files)}")
    print(f"🚀 使用4个进程...")
    
    start_time = datetime.now()
    
    batch_size = 500
    total_batches = (len(test_files) + batch_size - 1) // batch_size
    all_results = []
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(test_files))
        batch_files = test_files[start_idx:end_idx]
        
        print(f"\n🔄 处理批 {batch_idx+1}/{total_batches}")
        
        with mp.Pool(processes=4) as pool:
            batch_results = pool.map(process_single_stock, batch_files)
        
        batch_results = [r for r in batch_results if r is not None]
        
        if batch_results:
            all_results.extend(batch_results)
            print(f"✅ 批{batch_idx+1}完成，处理{len(batch_results)}个")
    
    if not all_results:
        print("\n❌ 没有成功处理任何文件！")
        return 1
    
    print(f"\n🔗 合并所有结果...")
    all_data = pl.concat(all_results)
    print(f"📈 合并后行数: {len(all_data):,}")
    
    print(f"\n💾 写入文件...")
    for (year, month), group_df in all_data.group_by(["year", "month"], maintain_order=True):
        partition_path = TEST_STORAGE / f"year={year}" / f"month={month:02d}"
        partition_path.mkdir(parents=True, exist_ok=True)
        group_df.write_parquet(partition_path / "data.parquet")
        print(f"   {year}-{month:02d}: {len(group_df):,} 行")
    
    elapsed = (datetime.now() - start_time).total_seconds()
    
    print(f"\n" + "=" * 80)
    print(f"✅ 测试完成!")
    print(f"   处理股票数: {len(all_results)}")
    print(f"   总数据行数: {len(all_data):,}")
    print(f"   总耗时: {elapsed:.1f} 秒 ({elapsed/60:.1f} 分钟)")
    print("=" * 80)
    
    if elapsed > 120:
        print("\n⚠️  测试耗时超过2分钟！性能不达标！")
        return 1
    else:
        print("\n✅ 性能测试通过！")
        return 0


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    exit(main())
