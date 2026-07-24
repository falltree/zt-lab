#!/usr/bin/env python3
"""
验证日线和60分钟raw数据在同一天的单位一致性
对比同一只股票在同一天的volume和amount总和
"""
import polars as pl
from pathlib import Path

daily_path = Path("/home/falltree/zt-lab/storage/raw/daily")
min60_path = Path("/home/falltree/zt-lab/storage/raw/min60")

print("=" * 80)
print(f"{'验证日线和60分钟raw数据同一天单位一致性':^78}")
print("=" * 80)

# 读取日线数据（2026年4月的数据）
daily_df = None
for year_dir in sorted(daily_path.glob("year=*")):
    if "year=2026" in str(year_dir):
        for month_dir in sorted(year_dir.glob("month=*")):
            if "month=04" in str(month_dir):
                f = month_dir / "data.parquet"
                if f.exists():
                    daily_df = pl.read_parquet(f)
                    break
        if daily_df is not None:
            break

# 读取60分钟数据（2026年4月的数据）
min60_df = None
for year_dir in sorted(min60_path.glob("year=*")):
    if "year=2026" in str(year_dir):
        for month_dir in sorted(year_dir.glob("month=*")):
            if "month=04" in str(month_dir):
                f = month_dir / "data.parquet"
                if f.exists():
                    min60_df = pl.read_parquet(f)
                    break
        if min60_df is not None:
            break

if daily_df is None or min60_df is None:
    print("\n❌ 无法找到2026年4月的数据")
    exit(1)

# 获取共同的股票
daily_symbols = set(daily_df['symbol'].unique().to_list())
min60_symbols = set(min60_df['symbol'].unique().to_list())
common_symbols = list(daily_symbols & min60_symbols)

print(f"\n📊 数据概况:")
print(f"   日线股票数: {len(daily_symbols)}")
print(f"   60分钟股票数: {len(min60_symbols)}")
print(f"   共同股票数: {len(common_symbols)}")

# 选择一个样本股票
sample_symbol = common_symbols[0]
print(f"\n🎯 选取样本股票: {sample_symbol}")

# 获取该股票的日线数据
daily_stock = daily_df.filter(daily_df["symbol"] == sample_symbol).sort("date")
print(f"\n📅 日线数据 ({len(daily_stock)}天):")

# 获取该股票的60分钟数据
min60_stock = min60_df.filter(min60_df["symbol"] == sample_symbol).sort("datetime")
print(f"📅 60分钟数据 ({len(min60_stock)}根K线)")

# 对比某一天的数据（选取第一个交易日）
if len(daily_stock) > 0 and len(min60_stock) > 0:
    first_day = daily_stock["date"][0]
    print(f"\n📆 对比日期: {first_day}")
    
    # 日线当天数据
    daily_day = daily_stock.filter(daily_stock["date"] == first_day)
    if len(daily_day) > 0:
        daily_row = daily_day.to_dicts()[0]
        print(f"\n📈 日线数据:")
        print(f"   开盘: {daily_row['open']:.2f}")
        print(f"   最高: {daily_row['high']:.2f}")
        print(f"   最低: {daily_row['low']:.2f}")
        print(f"   收盘: {daily_row['close']:.2f}")
        print(f"   成交量: {daily_row['volume']:,} 手")
        print(f"   成交额: {daily_row['amount']:.2f} 万元")
    
    # 60分钟当天数据
    min60_day = min60_stock.filter(min60_stock["datetime"].dt.date() == first_day)
    if len(min60_day) > 0:
        print(f"\n📈 60分钟数据 ({len(min60_day)}根K线):")
        total_vol = 0
        total_amt = 0
        
        print(f"   ┌──────────┬──────────┬──────────┬──────────┬──────────┬─────────────┬─────────────┐")
        print(f"   │   时间   │   开盘   │   最高   │   最低   │   收盘   │   成交量(手) │   成交额(万) │")
        print(f"   ├──────────┼──────────┼──────────┼──────────┼──────────┼─────────────┼─────────────┤")
        
        for row in min60_day.sort("datetime").to_dicts():
            dt = row["datetime"]
            time_str = dt.strftime("%H:%M")
            total_vol += row["volume"]
            total_amt += row["amount"]
            print(f"   │ {time_str:^8s} │ {row['open']:>8.2f} │ {row['high']:>8.2f} │ {row['low']:>8.2f} │ {row['close']:>8.2f} │ {row['volume']:>13,} │ {row['amount']:>13.2f} │")
        
        print(f"   └──────────┴──────────┴──────────┴──────────┴──────────┴─────────────┴─────────────┘")
        
        print(f"\n   60分钟合计:")
        print(f"   成交量: {total_vol:,} 手")
        print(f"   成交额: {total_amt:.2f} 万元")
        
        # 对比验证
        if len(daily_day) > 0:
            print(f"\n🔍 单位一致性验证:")
            print(f"   日线成交量: {daily_row['volume']:,} 手")
            print(f"   60分钟成交量: {total_vol:,} 手")
            print(f"   差异: {abs(daily_row['volume'] - total_vol):,} 手 ({abs(daily_row['volume'] - total_vol)/daily_row['volume']*100:.2f}%)")
            
            print(f"\n   日线成交额: {daily_row['amount']:.2f} 万元")
            print(f"   60分钟成交额: {total_amt:.2f} 万元")
            print(f"   差异: {abs(daily_row['amount'] - total_amt):.2f} 万元 ({abs(daily_row['amount'] - total_amt)/daily_row['amount']*100:.2f}%)")
            
            if abs(daily_row['volume'] - total_vol) < daily_row['volume'] * 0.01:
                print(f"\n✅ volume单位一致!")
            else:
                print(f"\n❌ volume单位不一致!")
            
            if abs(daily_row['amount'] - total_amt) < daily_row['amount'] * 0.01:
                print(f"✅ amount单位一致!")
            else:
                print(f"❌ amount单位不一致!")

print("\n" + "=" * 80)
