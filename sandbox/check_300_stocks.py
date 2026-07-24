"""查看300开头的股票"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
from core.path_guard import PathGuard

raw_path = PathGuard.get_raw_path("daily")

# 读取2024年1月的数据
data_file = raw_path / "year=2024" / "month=01" / "data.parquet"

if data_file.exists():
    df = pl.read_parquet(data_file)
    
    # 筛选300开头的股票
    df_300 = df.filter(pl.col("symbol").str.starts_with("300"))
    
    print(f"2024年1月300开头的数据行数: {len(df_300)}")
    
    # 查看有哪些300开头的股票
    symbols_300 = df_300.select("symbol").unique().sort("symbol")
    print(f"\n2024年1月有数据的300开头股票:")
    print(symbols_300)
    
    # 选择第一个300股票
    first_300 = symbols_300["symbol"][0]
    print(f"\n选择验证的股票: {first_300}")
    
    # 查看该股票在2024-01-04的数据
    target_date = pl.date(2024, 1, 4)
    stock_data = df_300.filter(
        (pl.col("symbol") == first_300) & (pl.col("date") == target_date)
    )
    
    print(f"\n{first_300} 在 2024-01-04 的数据:")
    if len(stock_data) > 0:
        print(stock_data.select(["date", "symbol", "open", "high", "low", "close", "volume", "amount"]))
    else:
        print("没有找到该日期的数据")
        # 查看该股票有哪些日期
        dates = df_300.filter(pl.col("symbol") == first_300).select("date").unique().sort("date")
        print(f"可用日期范围: {dates['date'].min()} 到 {dates['date'].max()}")
else:
    print("2024年1月数据文件不存在")
