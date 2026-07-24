#!/usr/bin/env python3
"""
从60分钟因子缓存中读取具体的K线数据
显示上海和深圳各一个股票，2024年1月和2026年1月第一个交易日的60分钟K线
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
    print(f"{f'📅 {target_year}年{target_month}月 60分钟K线数据':^98}")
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
        
        # 获取第一个交易日的所有60分钟K线
        first_date = stock_df["datetime"][0].date()
        day_df = stock_df.filter(pl.col("datetime").dt.date() == first_date)
        
        print(f"\n  ┌{'─' * 96}┐")
        print(f"  │  🏢 {stock_name} {stock}")
        print(f"  │  📅 日期: {first_date}")
        print(f"  │  📊 当日{len(day_df)}根60分钟K线")
        print(f"  ├{'─' * 96}┤")
        print(f"  │  {'时间':<18s} {'开盘':>10s} {'最高':>10s} {'最低':>10s} {'收盘':>10s} {'成交量':>15s} {'成交额':>15s}")
        print(f"  │  {'─' * 18} {'─' * 10} {'─' * 10} {'─' * 10} {'─' * 10} {'─' * 15} {'─' * 15}")
        
        for row in day_df.to_dicts():
            dt = row["datetime"]
            time_str = dt.strftime("%H:%M:%S")
            open_p = row["open"]
            high_p = row["high"]
            low_p = row["low"]
            close_p = row["close"]
            volume = row["volume"]
            amount = row["amount"]
            
            print(f"  │  {time_str:<18s} {open_p:>10.2f} {high_p:>10.2f} {low_p:>10.2f} {close_p:>10.2f} {volume:>15,.0f} {amount:>15,.2f}")
        
        print(f"  └{'─' * 96}┘")

print("\n✅ 完成!")
