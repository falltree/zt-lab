#!/usr/bin/env python3
"""
测试脚本：只处理300只股票，验证5分钟转60分钟逻辑是否正确
直接从备份的逻辑复制过来
"""
import os
import glob
import polars as pl
from pathlib import Path
from datetime import datetime
import tempfile
import shutil

# 配置
TDX_PATH = Path("/home/falltree/tdxraw/5min")
TEST_STORAGE_PATH = Path("/home/falltree/zt-lab/sandbox/test_min60_output")

def clear_test_output():
    """清空测试输出目录"""
    if TEST_STORAGE_PATH.exists():
        shutil.rmtree(TEST_STORAGE_PATH)
    TEST_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
    print(f"✅ 清空测试输出目录: {TEST_STORAGE_PATH}")

def process_single_file(txt_file):
    """处理单个5分钟文件，返回DataFrame"""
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
            "amount": amounts,
            "symbol": [symbol] * len(datetimes)
        })

        df = df.with_columns([
            pl.col("datetime").str.to_datetime("%Y/%m/%d %H:%M:%S")
        ])

        return df

    except Exception as e:
        print(f"❌ 处理文件失败 {txt_file}: {e}")
        return None

def test_300_stocks():
    """测试300只股票"""
    print("="*80)
    print("开始测试：300只股票的5分钟转60分钟")
    print("="*80)
    
    # 清空测试目录
    clear_test_output()
    
    # 获取文件列表
    txt_files = sorted(glob.glob(str(TDX_PATH / "*.txt")))
    print(f"📊 发现 {len(txt_files)} 个5分钟原始文件")
    
    # 取前300个
    test_files = txt_files[:300]
    print(f"🧪 只测试前 {len(test_files)} 个文件")
    
    # 处理所有文件
    print("\n⏳ 开始处理文件...")
    all_dfs = []
    
    for i, txt_file in enumerate(test_files):
        if (i + 1) % 50 == 0:
            print(f"  处理中 {i+1}/{len(test_files)}...")
        df = process_single_file(txt_file)
        if df is not None:
            all_dfs.append(df)
    
    if not all_dfs:
        print("❌ 没有成功处理任何文件！")
        return False
    
    print(f"\n✅ 成功处理 {len(all_dfs)} 个文件")
    
    # 合并
    print("🔗 合并DataFrames...")
    combined = pl.concat(all_dfs).sort(["symbol", "datetime"])
    
    unique_symbols = combined['symbol'].n_unique()
    print(f"📈 原始数据行数: {len(combined):,}, 股票数: {unique_symbols}")
    
    # 转换为60分钟
    print("🔄 开始5分钟转60分钟...")
    processed_symbols = 0
    all_resampled_dfs = []
    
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

        all_resampled_dfs.append(resampled)
        processed_symbols += 1

    print(f"✅ 转换完成，处理了 {processed_symbols} 只股票")
    
    # 合并所有resampled数据
    all_resampled = pl.concat(all_resampled_dfs)
    print(f"📊 转换后数据总行数: {len(all_resampled):,}")
    
    # 按月份分区写入
    print("\n💾 按月份分区写入数据...")
    for (year, month), group_df in all_resampled.group_by(["year", "month"], maintain_order=True):
        partition_path = TEST_STORAGE_PATH / f"year={year}" / f"month={month:02d}"
        partition_path.mkdir(parents=True, exist_ok=True)
        data_path = partition_path / "data.parquet"
        group_df.write_parquet(data_path)
        print(f"  写入 {year}-{month:02d}: {len(group_df):,} 行")
    
    # 验证结果
    print("\n" + "="*80)
    print("验证测试结果")
    print("="*80)
    
    # 统计写入的文件
    files = list(TEST_STORAGE_PATH.glob("**/data.parquet"))
    print(f"\n📦 生成的分区文件数: {len(files)}")
    
    # 统计股票数
    all_symbols = set()
    total_rows = 0
    for f in files:
        df = pl.read_parquet(f)
        total_rows += len(df)
        all_symbols.update(df['symbol'].unique().to_list())
    
    print(f"📈 60分钟数据总行数: {total_rows:,}")
    print(f"📊 60分钟数据股票数: {len(all_symbols)}")
    
    # 计算比例
    ratio = total_rows / len(combined)
    print(f"\n📊 5分钟数据行与60分钟数据行比例: 1:{1/ratio:.1f}")
    
    # 抽样检查几只股票
    print("\n" + "="*80)
    print("抽样检查数据完整性")
    print("="*80)
    
    sample_symbols = list(all_symbols)[:3]
    for symbol in sample_symbols:
        print(f"\n📌 股票 {symbol}:")
        
        # 读取原始5分钟数据中这只股票的
        original_count = len(combined.filter(pl.col('symbol') == symbol))
        
        # 读取60分钟数据中这只股票的
        min60_count = 0
        for f in files:
            df = pl.read_parquet(f)
            df = df.filter(pl.col('symbol') == symbol)
            min60_count += len(df)
        
        print(f"   5分钟原始数据行数: {original_count:,}")
        print(f"   60分钟数据行数: {min60_count:,}")
        print(f"   转换比例: 1:{original_count/min60_count:.1f}")
    
    print("\n" + "="*80)
    
    # 检查是否通过
    passed = True
    if len(all_symbols) < 250:  # 至少要有250只股票以上
        print(f"❌ 失败：股票数只有 {len(all_symbols)}, 太少了！")
        passed = False
    elif total_rows < 1000:  # 至少要有1000行以上
        print(f"❌ 失败：数据行数只有 {total_rows:,}, 太少了！")
        passed = False
    else:
        print("✅ 测试通过！")
    
    print("="*80)
    return passed

if __name__ == "__main__":
    success = test_300_stocks()
    exit(0 if success else 1)
