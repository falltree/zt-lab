#!/usr/bin/env python3
"""
从60分钟因子缓存中读取股票数据 - 横向并排显示版本
将同一日期的4根60分钟K线并排显示，方便对比
"""
import polars as pl
from pathlib import Path

FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 选择股票
sh_stock = "600036"  # 招商银行 - 上海
sz_stock = "000858"  # 五粮液 - 深圳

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

print("=" * 150)
print(f"{'60分钟因子数据展示 - 横向并排对比':^148}")
print("=" * 150)
print(f"\n📊 选择的股票:")
print(f"   上海股票 (SH): {sh_stock} - 招商银行")
print(f"   深圳股票 (SZ): {sz_stock} - 五粮液")

for stock, stock_name in [(sh_stock, "招商银行"), (sz_stock, "五粮液")]:
    print(f"\n{'='*150}")
    print(f"{f'🏢 {stock} - {stock_name}':^148}")
    print(f"{'='*150}")
    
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
        
        print(f"\n   📅 {date_str}")
        print(f"   {'-'*148}")
        
        # 获取4根K线数据
        klines = sorted(day_data.to_dicts(), key=lambda x: x['datetime'])
        
        # 打印表头
        print(f"   {'时间':^12s} | {'开盘':^8s} {'最高':^8s} {'最低':^8s} {'收盘':^8s} | {'成交量':^10s} | {'pdi':^7s} {'adx':^7s} {'rsi1':^7s} {'cci':^8s} {'macd':^8s}", end="")
        for i in range(1, 4):
            print(f" | {'时间':^12s} | {'开盘':^8s} {'最高':^8s} {'最低':^8s} {'收盘':^8s} | {'成交量':^10s} | {'pdi':^7s} {'adx':^7s} {'rsi1':^7s} {'cci':^8s} {'macd':^8s}", end="")
        print()
        
        # 打印分隔线
        print(f"   {'-'*12}-+-{'-'*35}-+-{'-'*10}-+-{'-'*38}", end="")
        for i in range(1, 4):
            print(f"-+-{'-'*12}-+-{'-'*35}-+-{'-'*10}-+-{'-'*38}", end="")
        print()
        
        # 打印K线数据
        for i, kline in enumerate(klines):
            if i > 0:
                print("   ", end="")
            
            dt = kline["datetime"]
            time_str = dt.strftime("%H:%M:%S")
            
            print(f"{time_str:^12s} | "
                  f"{kline['open']:>8.2f} {kline['high']:>8.2f} {kline['low']:>8.2f} {kline['close']:>8.2f} | "
                  f"{kline['volume']:>10,} | "
                  f"{kline.get('pdi', 0):>7.2f} {kline.get('adx', 0):>7.2f} {kline.get('rsi1', 0):>7.2f} {kline.get('cci', 0):>8.2f} {kline.get('macd', 0):>8.3f}", end="")
        
        print()
        print(f"   {'-'*148}")
        
        # 打印完整因子汇总
        print(f"\n   📊 因子汇总 (第1根K线):")
        print(f"   ┌──────────────────────────────────────────────────────────────────────────────────────┐")
        print(f"   │ DMI:  pdi={klines[0].get('pdi',0):.4f}  mdi={klines[0].get('mdi',0):.4f}  adx={klines[0].get('adx',0):.4f}")
        print(f"   │ RSI:  rsi1={klines[0].get('rsi1',0):.4f}  rsi2={klines[0].get('rsi2',0):.4f}  rsi3={klines[0].get('rsi3',0):.4f}")
        print(f"   │ KDJ:  k={klines[0].get('k',0):.4f}  d={klines[0].get('d',0):.4f}  j={klines[0].get('j',0):.4f}")
        print(f"   │ MACD: dif={klines[0].get('dif',0):.4f}  dea={klines[0].get('dea',0):.4f}  macd={klines[0].get('macd',0):.4f}")
        print(f"   │ CCI:  cci={klines[0].get('cci',0):.4f}")
        print(f"   │ ADTM: adtm={klines[0].get('adtm',0):.4f}")
        print(f"   │ VOL:  vol={klines[0].get('vol',0):,}  mavol5={klines[0].get('mavol5',0):,}  mavol35={klines[0].get('mavol35',0):,.0f}")
        print(f"   │ BOLL: mb={klines[0].get('mb',0):.4f}  ub={klines[0].get('ub',0):.4f}  lb={klines[0].get('lb',0):.4f}")
        print(f"   └──────────────────────────────────────────────────────────────────────────────────────┘")

print(f"\n{'='*150}")
print(f"{'展示完成!':^148}")
print(f"{'='*150}")
