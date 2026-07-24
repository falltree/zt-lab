#!/usr/bin/env python3
"""
从60分钟因子缓存中读取股票数据 - 纵向显示版本
显示上海和深圳各一个股票，2024年1月和2026年1月第一个交易日的4根60分钟K线和全部33个因子
"""
import polars as pl
from pathlib import Path

FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 选择股票
sh_stock = "600036"  # 招商银行 - 上海
sz_stock = "000858"  # 五粮液 - 深圳

# 33个因子分组
factor_groups = [
    ("DMI", ['pdi', 'mdi', 'adx']),
    ("DXQR", ['qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd']),
    ("ZLCC", ['zl1', 'zl2', 'zl3', 'zl6', 'zl12']),
    ("RSI", ['rsi1', 'rsi2', 'rsi3']),
    ("KDJ", ['k', 'd', 'j']),
    ("CCI", ['cci']),
    ("ADTM", ['adtm']),
    ("VOL", ['vol', 'mavol5', 'mavol35']),
    ("BOLL", ['mb', 'ub', 'lb', 'band_width', 'bb']),
    ("MACD", ['dif', 'dea', 'macd'])
]

def load_factor_data(symbol):
    all_dfs = []
    for year_dir in sorted(FACTOR_PATH.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            f = month_dir / "data.parquet"
            if f.exists():
                df = pl.read_parquet(f)
                df = df.filter(df["symbol"] == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs).sort("datetime")
    return df

def get_first_trading_day(df, year, month):
    filtered = df.filter(
        (df["datetime"].dt.year() == year) & 
        (df["datetime"].dt.month() == month)
    )
    
    if len(filtered) == 0:
        return None
    
    first_date = filtered["datetime"][0].date()
    return filtered.filter(filtered["datetime"].dt.date() == first_date)

print("=" * 80)
print(f"{'60分钟因子数据展示 - 完整33个因子':^78}")
print("=" * 80)
print(f"\n📊 选择的股票:")
print(f"   上海股票 (SH): {sh_stock} - 招商银行")
print(f"   深圳股票 (SZ): {sz_stock} - 五粮液")

for stock, stock_name in [(sh_stock, "招商银行"), (sz_stock, "五粮液")]:
    print(f"\n{'='*80}")
    print(f"{f'🏢 {stock} - {stock_name}':^78}")
    print(f"{'='*80}")
    
    df = load_factor_data(stock)
    if df is None:
        print(f"   ❌ 没有找到数据")
        continue
    
    for year, month in [(2024, 1), (2026, 1)]:
        day_data = get_first_trading_day(df, year, month)
        
        if day_data is None or len(day_data) == 0:
            print(f"\n   📅 {year}年{month}月: ❌ 没有数据")
            continue
        
        first_dt = day_data["datetime"][0]
        date_str = first_dt.strftime("%Y年%m月%d日")
        
        print(f"\n   📅 {date_str} ({len(day_data)}根60分钟K线)")
        
        for idx, row in enumerate(day_data.to_dicts()):
            dt = row["datetime"]
            time_str = dt.strftime("%H:%M:%S")
            
            print(f"\n   {'-'*76}")
            print(f"   [{idx+1}] 60分钟K线 | 时间: {time_str}")
            print(f"   {'-'*76}")
            
            # K线基本数据
            print(f"   ┌─────────────────────────────────────────────────────────────┐")
            print(f"   │ 开盘价: {row['open']:>12.2f}    最高价: {row['high']:>12.2f} │")
            print(f"   │ 最低价: {row['low']:>12.2f}    收盘价: {row['close']:>12.2f} │")
            print(f"   │ 成交量: {row['volume']:>12,}    成交额: {row['amount']:>12,.0f} │")
            print(f"   └─────────────────────────────────────────────────────────────┘")
            
            # 因子数据 - 纵向显示
            for group_name, factors in factor_groups:
                print(f"\n   【{group_name}】")
                for factor in factors:
                    value = row.get(factor, "N/A")
                    if isinstance(value, float):
                        if abs(value) > 1000:
                            print(f"      {factor:12s} = {value:,.0f}")
                        else:
                            print(f"      {factor:12s} = {value:.6f}")
                    else:
                        print(f"      {factor:12s} = {value}")
        
        print(f"\n   {'='*76}")

print(f"\n{'='*80}")
print(f"{'展示完成!':^78}")
print(f"{'='*80}")
