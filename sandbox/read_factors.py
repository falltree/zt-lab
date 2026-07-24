#!/usr/bin/env python3
"""
从60分钟因子缓存中读取数据
显示上海和深圳各一个股票，2024年1月和2026年1月第一个交易日的因子
"""
import polars as pl
from pathlib import Path

# 因子存储路径
FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 直接指定股票（确保有足够的数据）
sh_stock = "600000"  # 浦发银行 - 上海
sz_stock = "000001"  # 平安银行 - 深圳

print("=" * 100)
print(f"{'选择的股票':^98}")
print("=" * 100)
print(f"  上海股票 (SH): {sh_stock}")
print(f"  深圳股票 (SZ): {sz_stock}")

# 读取指定月份的数据
for target_year, target_month in [(2024, 1), (2026, 1)]:
    print(f"\n{'=' * 100}")
    print(f"{f'📅 {target_year}年{target_month}月':^98}")
    print("=" * 100)
    
    # 读取该月数据
    year_dir = FACTOR_PATH / f"year={target_year}"
    month_dir = year_dir / f"month={target_month:02d}"
    parquet_file = month_dir / "data.parquet"
    
    if not parquet_file.exists():
        print(f"  ⚠️ {target_year}年{target_month}月的数据不存在")
        continue
    
    df = pl.read_parquet(parquet_file)
    
    # 分别获取两个股票的数据
    for stock in [sh_stock, sz_stock]:
        stock_name = "SH" if str(stock).startswith("6") else "SZ"
        stock_df = df.filter(pl.col("symbol") == stock).sort("datetime")
        
        if len(stock_df) == 0:
            print(f"\n  ⚠️ {stock_name} {stock} 在 {target_year}年{target_month}月没有数据")
            continue
        
        # 获取第一个交易日（将DataFrame转成字典）
        first_dict = stock_df.head(1).to_dicts()[0]
        first_datetime = first_dict["datetime"]
        
        print(f"\n  ┌{'─' * 96}┐")
        print(f"  │  🏢 {stock_name} {stock}")
        print(f"  │  📅 第一个交易日: {first_datetime}")
        print(f"  ├{'─' * 96}┤")
        
        # 获取所有因子列（排除非因子列）
        exclude_cols = ["symbol", "datetime", "year", "month", 
                        "open", "high", "low", "close", "volume", "amount", "vol"]
        factor_cols = [col for col in df.columns if col not in exclude_cols]
        
        # 显示所有因子（分两列显示）
        half = (len(factor_cols) + 1) // 2
        for i in range(half):
            col1 = factor_cols[i]
            val1 = first_dict[col1]
            val1_str = f"{val1:,.8f}" if isinstance(val1, float) else str(val1)
            
            if i + half < len(factor_cols):
                col2 = factor_cols[i + half]
                val2 = first_dict[col2]
                val2_str = f"{val2:,.8f}" if isinstance(val2, float) else str(val2)
                print(f"  │  {col1:20s} : {val1_str:20s}  │  {col2:20s} : {val2_str:20s}")
            else:
                print(f"  │  {col1:20s} : {val1_str:20s}")
        
        print(f"  └{'─' * 96}┘")

print("\n✅ 完成!")
