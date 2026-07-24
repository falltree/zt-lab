"""
简单测试调试引擎
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
from pathlib import Path

from core.path_guard import PathGuard


def test_simple():
    """简单测试"""
    raw_path = PathGuard.get_raw_path("daily")
    data_file = raw_path / "year=2024" / "month=01" / "data.parquet"
    
    df = pl.read_parquet(data_file)
    
    # 检查有哪些股票
    symbols = df["symbol"].unique().to_list()
    print(f"Available symbols: {len(symbols)}")
    print(f"First 10 symbols: {symbols[:10]}")
    
    # 检查是否有600519
    if "600519" in symbols:
        print("Found 600519")
        df_600519 = df.filter(pl.col("symbol") == "600519")
        print(f"Rows for 600519: {len(df_600519)}")
        print(df_600519.select(["date", "close"]).head(10))
    else:
        print("600519 not found!")
        
    # 测试简单的RSI计算
    print("\nTesting simple RSI calculation:")
    df_test = df.filter(pl.col("symbol") == symbols[0]).sort("date").head(20)
    print(f"Testing with symbol: {symbols[0]}")
    
    df_test = df_test.with_columns([
        (pl.col("close") - pl.col("close").shift(1)).alias("delta"),
        pl.when(pl.col("delta") > 0).then(pl.col("delta")).otherwise(0).alias("gain"),
        pl.when(pl.col("delta") < 0).then(-pl.col("delta")).otherwise(0).alias("loss"),
        pl.col("gain").rolling_sum(6, min_periods=1).alias("gain_sum6"),
        pl.col("loss").rolling_sum(6, min_periods=1).alias("loss_sum6"),
        (100 * pl.col("gain_sum6") / (pl.col("gain_sum6") + pl.col("loss_sum6"))).alias("rsi1"),
    ])
    
    print(df_test.select(["date", "close", "delta", "gain", "loss", "gain_sum6", "loss_sum6", "rsi1"]))


if __name__ == "__main__":
    test_simple()
