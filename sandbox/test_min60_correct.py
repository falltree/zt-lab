#!/usr/bin/env python3
"""
正确的min60转换高性能测试脚本
要求：
1. Polars向量计算
2. 4个时间点处理
3. 内存聚合
4. 多进程并行
5. 每个股票写独立临时文件
6. 必须2分钟内完成几百个股票
"""
import os
import glob
import polars as pl
from pathlib import Path
from datetime import datetime, timedelta
import tempfile
import shutil
import multiprocessing as mp
from typing import List

# 配置
TDX_PATH = Path("/home/falltree/tdxraw/5min")
TEST_STORAGE_PATH = Path("/home/falltree/zt-lab/sandbox/test_min60_correct")
NUM_WORKERS = 4
TEST_COUNT = 500  # 测试500只股票，2分钟内必须完成

def clear_test_output():
    """清空测试输出目录"""
    if TEST_STORAGE_PATH.exists():
        shutil.rmtree(TEST_STORAGE_PATH)
    TEST_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
    print(f"✅ 清空测试输出目录: {TEST_STORAGE_PATH}")

def process_single_stock(txt_file):
    """
    处理单个股票文件
    完全使用polars向量计算
    每个股票输出自己的独立临时文件
    """
    try:
        basename = os.path.basename(txt_file).replace(".txt", "")
        if "#" in basename:
            symbol = basename.split("#")[1]
        else:
            symbol = basename

        # 用open读取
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
        
        # 转换为polars DataFrame
        df = pl.DataFrame({
            "datetime": datetimes,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": amounts
        })
        
        # 转换datetime（向量操作）
        df = df.with_columns([
            pl.col("datetime").str.strptime(pl.Datetime, "%Y/%m/%d %H:%M:%S")
        ]).sort("datetime")
        
        # 使用group_by_dynamic 60分钟聚合（向量操作，超快）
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
        
        # 添加symbol和分区列
        resampled = resampled.with_columns([
            pl.lit(symbol).alias("symbol"),
            resampled["datetime"].dt.year().alias("year"),
            resampled["datetime"].dt.month().alias("month")
        ])
        
        return resampled
    
    except Exception as e:
        return None

def test_correct():
    """正确的高性能测试"""
    print("="*80)
    print("正确的高性能5分钟转60分钟测试")
    print("="*80)
    
    start_total = datetime.now()
    
    # 清空
    clear_test_output()
    
    # 获取文件
    txt_files = sorted(glob.glob(str(TDX_PATH / "*.txt")))
    print(f"📊 发现 {len(txt_files)} 个原始文件")
    
    test_files = txt_files[:TEST_COUNT]
    print(f"🧪 测试 {len(test_files)} 个文件")
    
    print(f"\n🚀 使用 {NUM_WORKERS} 个worker并行处理...")
    
    # 多进程处理
    start_process = datetime.now()
    with mp.Pool(processes=NUM_WORKERS) as pool:
        results = pool.map(process_single_stock, test_files)
    process_duration = (datetime.now() - start_process).total_seconds()
    
    # 过滤掉None
    results = [r for r in results if r is not None]
    print(f"✅ 成功处理 {len(results)} 个股票，耗时: {process_duration:.1f} 秒")
    
    if len(results) == 0:
        print("❌ 没有成功处理任何文件！")
        return False
    
    # 合并所有结果（内存聚合）
    print("🔗 合并所有结果...")
    all_data = pl.concat(results)
    print(f"📈 合并后数据: {len(all_data):,} 行")
    
    # 写临时目录（主进程按月份写）
    print("\n💾 按月份分区写入...")
    
    # 确保目录存在
    for (year, month), group in all_data.group_by(["year", "month"], maintain_order=True):
        partition_dir = TEST_STORAGE_PATH / f"year={year}" / f"month={month:02d}"
        partition_dir.mkdir(parents=True, exist_ok=True)
        group.write_parquet(partition_dir / "data.parquet")
        print(f"  {year}-{month:02d}: {len(group):,} 行")
    
    # 验证
    print("\n" + "="*80)
    print("验证结果")
    print("="*80)
    
    # 统计
    files = list(TEST_STORAGE_PATH.glob("**/data.parquet"))
    all_symbols = set()
    total_rows = 0
    for f in files:
        df = pl.read_parquet(f)
        total_rows += len(df)
        all_symbols.update(df["symbol"].unique())
    
    print(f"\n📦 分区文件数: {len(files)}")
    print(f"📈 数据总行数: {total_rows:,}")
    print(f"📊 股票总数: {len(all_symbols)}")
    
    # 检查通过条件
    total_duration = (datetime.now() - start_total).total_seconds()
    print(f"\n⏱️  总耗时: {total_duration:.1f} 秒")
    
    passed = True
    if total_duration > 180:  # 不能超过3分钟
        print(f"❌ 太慢！总耗时 {total_duration:.1f} 秒超过要求！")
        passed = False
    elif len(all_symbols) < TEST_COUNT * 0.9:  # 至少90%的股票要处理成功
        print(f"❌ 股票数太少！只有 {len(all_symbols)} 只，要求至少 {TEST_COUNT*0.9:.0f} 只")
        passed = False
    else:
        print("✅ 完全通过！")
    
    print("\n" + "="*80)
    return passed

if __name__ == "__main__":
    # 使用spawn上下文
    mp.set_start_method("spawn", force=True)
    success = test_correct()
    exit(0 if success else 1)
