#!/usr/bin/env python3
"""
检查日线和60分钟raw数据中vol和amount的单位是否一致
"""
import polars as pl
from pathlib import Path

# 读取日线raw数据
daily_path = Path("/home/falltree/zt-lab/storage/raw/daily")
min60_path = Path("/home/falltree/zt-lab/storage/raw/min60")

print("=" * 80)
print(f"{'检查日线和60分钟raw数据单位一致性':^78}")
print("=" * 80)

# 读取日线数据样本
print("\n📊 日线raw数据样本:")
daily_df = None
for year_dir in sorted(daily_path.glob("year=*"))[:2]:
    for month_dir in sorted(year_dir.glob("month=*"))[:2]:
        f = month_dir / "data.parquet"
        if f.exists():
            daily_df = pl.read_parquet(f)
            break
    if daily_df is not None:
        break

if daily_df is not None:
    sample = daily_df.head(5)
    print(f"   列名: {list(daily_df.columns)}")
    print(f"   数据类型:")
    for col in ['volume', 'amount']:
        print(f"      {col}: {daily_df[col].dtype}")
    
    print(f"\n   样本数据:")
    print(f"   ┌──────────┬────────────────┬────────────────┬────────────────┐")
    print(f"   │  symbol  │    volume      │     amount     │     date       │")
    print(f"   ├──────────┼────────────────┼────────────────┼────────────────┤")
    for row in sample.to_dicts():
        print(f"   │ {row['symbol']:8s} │ {row['volume']:>14,} │ {row['amount']:>14,.2f} │ {row['date']} │")
    print(f"   └──────────┴────────────────┴────────────────┴────────────────┘")
    
    # 分析vol单位
    vol_values = daily_df['volume'].unique().sort()
    print(f"\n   volume统计:")
    print(f"      最小值: {vol_values.min()}")
    print(f"      最大值: {vol_values.max()}")
    print(f"      平均值: {daily_df['volume'].mean():,.0f}")
    
    # 分析amount单位
    amount_values = daily_df['amount'].unique().sort()
    print(f"   amount统计:")
    print(f"      最小值: {amount_values.min()}")
    print(f"      最大值: {amount_values.max()}")
    print(f"      平均值: {daily_df['amount'].mean():,.2f}")

# 读取60分钟数据样本
print("\n📊 60分钟raw数据样本:")
min60_df = None
for year_dir in sorted(min60_path.glob("year=*"))[:2]:
    for month_dir in sorted(year_dir.glob("month=*"))[:2]:
        f = month_dir / "data.parquet"
        if f.exists():
            min60_df = pl.read_parquet(f)
            break
    if min60_df is not None:
        break

if min60_df is not None:
    sample = min60_df.head(5)
    print(f"   列名: {list(min60_df.columns)}")
    print(f"   数据类型:")
    for col in ['volume', 'amount']:
        print(f"      {col}: {min60_df[col].dtype}")
    
    print(f"\n   样本数据:")
    print(f"   ┌──────────┬────────────────┬────────────────┬────────────────┐")
    print(f"   │  symbol  │    volume      │     amount     │    datetime    │")
    print(f"   ├──────────┼────────────────┼────────────────┼────────────────┤")
    for row in sample.to_dicts():
        dt = row['datetime']
        print(f"   │ {row['symbol']:8s} │ {row['volume']:>14,} │ {row['amount']:>14,.2f} │ {dt} │")
    print(f"   └──────────┴────────────────┴────────────────┴────────────────┘")
    
    # 分析vol单位
    vol_values = min60_df['volume'].unique().sort()
    print(f"\n   volume统计:")
    print(f"      最小值: {vol_values.min()}")
    print(f"      最大值: {vol_values.max()}")
    print(f"      平均值: {min60_df['volume'].mean():,.0f}")
    
    # 分析amount单位
    amount_values = min60_df['amount'].unique().sort()
    print(f"   amount统计:")
    print(f"      最小值: {amount_values.min()}")
    print(f"      最大值: {amount_values.max()}")
    print(f"      平均值: {min60_df['amount'].mean():,.2f}")

# 对比分析
if daily_df is not None and min60_df is not None:
    print("\n🔍 单位对比分析:")
    
    # 获取同一只股票的数据进行对比
    daily_symbols = set(daily_df['symbol'].unique().to_list())
    min60_symbols = set(min60_df['symbol'].unique().to_list())
    common_symbols = daily_symbols & min60_symbols
    
    if common_symbols:
        sample_symbol = list(common_symbols)[0]
        print(f"   选取股票: {sample_symbol}")
        
        daily_stock = daily_df.filter(daily_df['symbol'] == sample_symbol)
        min60_stock = min60_df.filter(min60_df['symbol'] == sample_symbol)
        
        if len(daily_stock) > 0 and len(min60_stock) > 0:
            daily_vol_sum = daily_stock['volume'].sum()
            min60_vol_sum = min60_stock['volume'].sum()
            
            daily_amount_sum = daily_stock['amount'].sum()
            min60_amount_sum = min60_stock['amount'].sum()
            
            print(f"\n   volume对比:")
            print(f"      日线总和: {daily_vol_sum:,}")
            print(f"      60分钟总和: {min60_vol_sum:,}")
            print(f"      比例 (60分钟/日线): {min60_vol_sum/daily_vol_sum:.4f}")
            
            print(f"\n   amount对比:")
            print(f"      日线总和: {daily_amount_sum:,.2f}")
            print(f"      60分钟总和: {min60_amount_sum:,.2f}")
            print(f"      比例 (60分钟/日线): {min60_amount_sum/daily_amount_sum:.4f}")
            
            # 判断单位是否一致
            if abs(min60_vol_sum/daily_vol_sum - 1) < 0.01:
                print(f"\n   ✅ volume单位一致!")
            else:
                print(f"\n   ❌ volume单位不一致! 60分钟/日线 = {min60_vol_sum/daily_vol_sum:.2f}")
                
                if min60_vol_sum/daily_vol_sum > 90:
                    print(f"      可能: 日线是手(×100), 60分钟是股")
                elif min60_vol_sum/daily_vol_sum < 0.02:
                    print(f"      可能: 日线是股, 60分钟是手(×100)")
            
            if abs(min60_amount_sum/daily_amount_sum - 1) < 0.01:
                print(f"   ✅ amount单位一致!")
            else:
                print(f"   ❌ amount单位不一致! 60分钟/日线 = {min60_amount_sum/daily_amount_sum:.2f}")

print("\n" + "=" * 80)
