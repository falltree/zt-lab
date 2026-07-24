import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

import glob
import polars as pl
from core.path_guard import PathGuard

print(f"🔍 调试60分钟数据差异")
print(f"{'='*70}")

# 获取数据路径
daily_path = PathGuard.get_raw_path("daily")
min60_path = PathGuard.get_raw_path("min60")

# 读取示例数据
daily_files = glob.glob(os.path.join(daily_path, "year=2024", "month=01", "data.parquet"))
min60_files = glob.glob(os.path.join(min60_path, "year=2024", "month=01", "data.parquet"))

if daily_files and min60_files:
    daily_df = pl.read_parquet(daily_files[0])
    min60_df = pl.read_parquet(min60_files[0])
    
    print(f"日线数据示例:")
    print(daily_df.head(5))
    print(f"\n60分钟数据示例:")
    print(min60_df.head(10))
    
    # 查看时间分布
    print(f"\n📊 60分钟时间分布:")
    min60_times = min60_df["datetime"].dt.time().unique().sort()
    print(f"   时间点: {min60_times}")
    
    # 检查某只股票的数据
    sample_symbol = daily_df["symbol"].unique()[0]
    print(f"\n📈 股票 {sample_symbol} 的数据:")
    
    daily_stock = daily_df.filter(pl.col("symbol") == sample_symbol).sort("date")
    min60_stock = min60_df.filter(pl.col("symbol") == sample_symbol).sort("datetime")
    
    print(f"   日线记录数: {len(daily_stock)}")
    print(f"   60分钟记录数: {len(min60_stock)}")
    
    if len(daily_stock) > 0 and len(min60_stock) > 0:
        date = daily_stock["date"][0]
        print(f"\n   日期: {date}")
        
        daily_row = daily_stock.filter(pl.col("date") == date)
        print(f"   日线数据:")
        print(f"     开盘: {daily_row['open'].to_list()[0]}, 最高: {daily_row['high'].to_list()[0]}, 最低: {daily_row['low'].to_list()[0]}, 收盘: {