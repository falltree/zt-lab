"""查看可用股票和2026年1月数据"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
from core.path_guard import PathGuard
import polars as pl

raw_path = PathGuard.get_raw_path("daily")

# 读取2026年1月数据
data_file = raw_path / "year=2026" / "month=01" / "data.parquet"

if data_file.exists():
    df = pl.read_parquet(data_file)
    print(f"2026年1月数据行数: {len(df)}")
    
    # 查看有哪些股票
    symbols = df.select("symbol").unique()
    print(f"\n2026年1月有数据的股票:")
    print(symbols)
    
    # 查看日期范围
    dates = df.select("date").unique().sort("date")
    print(f"\n2026年1月日期范围:")
    print(dates)
    
    # 第一个交易日
    first_date = dates.select(pl.min("date")).collect() if hasattr(dates, 'lazy') else dates["date"].min()
    print(f"\n2026年1月第一个交易日: {first_date}")
    
    # 查看该日期的所有股票数据
    if hasattr(dates, 'lazy'):
        first_day_df = df.filter(pl.col("date") == first_date)
    else:
        first_day_df = df.filter(pl.col("date") == dates["date"].min())
    
    print(f"\n第一个交易日数据行数: {len(first_day_df)}")
    print("\n第一个交易日的部分股票数据:")
    print(first_day_df.head(20))
else:
    print("2026年1月数据文件不存在")
    # 查看有哪些年月的数据
    print("\n可用的数据年月:")
    import os
    for year_dir in raw_path.iterdir():
        if year_dir.is_dir():
            for month_dir in year_dir.iterdir():
                if month_dir.is_dir() and (month_dir / "data.parquet").exists():
                    print(f"  {year_dir.name}/{month_dir.name}")
