#!/usr/bin/env python3
"""
检查60分钟raw数据的时间点
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.path_guard import PathGuard
import polars as pl

def check_min60_time():
    # 读取一个60分钟的raw数据分区
    factor_path = PathGuard.get_raw_path('min60')
    print(f"60分钟raw数据路径: {factor_path}")
    
    # 找一个分区文件
    partitions = sorted(factor_path.glob('year=*/month=*/*.parquet'))
    if not partitions:
        print("找不到60分钟raw数据")
        return
    
    # 读取最新的分区
    latest_partition = partitions[-1]
    print(f"读取分区: {latest_partition}")
    
    df = PathGuard.read_parquet(latest_partition)
    print(f"数据行数: {len(df)}")
    print(f"列: {df.columns}")
    
    # 显示前20条数据的时间
    print("\n前20条数据的时间:")
    sample = df.head(20)
    for row in sample.iter_rows(named=True):
        symbol = row['symbol']
        dt = row['datetime']
        print(f"  {symbol}: {dt}")
    
    # 检查时间点格式
    print("\n检查时间点:")
    times = df['datetime'].unique().head(20)
    for t in times:
        print(f"  {t}")

if __name__ == "__main__":
    check_min60_time()
