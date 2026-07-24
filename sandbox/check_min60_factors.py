#!/usr/bin/env python3
"""
检查60分钟因子缓存的时间点
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.path_guard import PathGuard
import polars as pl

def check_min60_factors():
    # 读取60分钟因子缓存
    factor_path = PathGuard.get_factor_path('min60')
    print(f"60分钟因子路径: {factor_path}")
    
    # 找一个分区文件
    partitions = sorted(factor_path.glob('year=*/month=*/*.parquet'))
    if not partitions:
        print("找不到60分钟因子数据")
        return False
    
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
    print("\n唯一时间点:")
    times = df['datetime'].unique().sort().head(20)
    for t in times:
        print(f"  {t}")
    
    # 验证时间点是否正确
    correct_times = ['10:30', '11:30', '14:00', '15:00']
    time_strs = [t.strftime('%H:%M') for t in times]
    all_correct = all(t in correct_times for t in time_strs)
    
    print(f"\n时间点验证: {'✓ 正确' if all_correct else '✗ 错误'}")
    return all_correct

if __name__ == "__main__":
    check_min60_factors()
