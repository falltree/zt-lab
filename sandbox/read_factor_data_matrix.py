#!/usr/bin/env python3
"""
从60分钟因子缓存中读取股票数据 - 33行×4列表格显示版本
每行显示一个因子，每列显示一根60分钟K线的该因子值
"""
import polars as pl
from pathlib import Path

FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 选择股票
sh_stock = "600036"  # 招商银行 - 上海
sz_stock = "000858"  # 五粮液 - 深圳

# 33个因子列表（按顺序）
factor_list = [
    'pdi', 'mdi', 'adx',           # DMI (3)
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',  # DXQR (6)
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12',    # ZLCC (5)
    'rsi1', 'rsi2', 'rsi3',        # RSI (3)
    'k', 'd', 'j',                 # KDJ (3)
    'cci',                         # CCI (1)
    'adtm',                        # ADTM (1)
    'vol', 'mavol5', 'mavol35',     # VOL (3)
    'mb', 'ub', 'lb', 'band_width', 'bb',  # BOLL (5)
    'dif', 'dea', 'macd'           # MACD (3)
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

print("=" * 120)
print(f"{'60分钟因子数据展示 - 33因子 × 4K线矩阵':^118}")
print("=" * 120)

for stock, stock_name in [(sh_stock, "招商银行"), (sz_stock, "五粮液")]:
    print(f"\n{'='*120}")
    print(f"{f'🏢 {stock} - {stock_name}':^118}")
    print(f"{'='*120}")
    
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
        
        klines = sorted(day_data.to_dicts(), key=lambda x: x['datetime'])
        kline_times = [k['datetime'].strftime("%H:%M") for k in klines]
        
        print(f"\n   📅 {date_str}")
        print(f"   ┌──────────┬────────────────┬────────────────┬────────────────┬────────────────┐")
        print(f"   │   因子   │   K线1 {kline_times[0]:6s}   │   K线2 {kline_times[1]:6s}   │   K线3 {kline_times[2]:6s}   │   K线4 {kline_times[3]:6s}   │")
        print(f"   ├──────────┼────────────────┼────────────────┼────────────────┼────────────────┤")
        
        # 先打印K线基本数据
        print(f"   │   开盘   │ {klines[0]['open']:>16.2f} │ {klines[1]['open']:>16.2f} │ {klines[2]['open']:>16.2f} │ {klines[3]['open']:>16.2f} │")
        print(f"   │   最高   │ {klines[0]['high']:>16.2f} │ {klines[1]['high']:>16.2f} │ {klines[2]['high']:>16.2f} │ {klines[3]['high']:>16.2f} │")
        print(f"   │   最低   │ {klines[0]['low']:>16.2f} │ {klines[1]['low']:>16.2f} │ {klines[2]['low']:>16.2f} │ {klines[3]['low']:>16.2f} │")
        print(f"   │   收盘   │ {klines[0]['close']:>16.2f} │ {klines[1]['close']:>16.2f} │ {klines[2]['close']:>16.2f} │ {klines[3]['close']:>16.2f} │")
        print(f"   │   成交量 │ {klines[0]['volume']:>16,} │ {klines[1]['volume']:>16,} │ {klines[2]['volume']:>16,} │ {klines[3]['volume']:>16,} │")
        print(f"   ├──────────┼────────────────┼────────────────┼────────────────┼────────────────┤")
        
        # 打印33个因子
        for factor in factor_list:
            values = []
            for kline in klines:
                val = kline.get(factor, 0)
                if isinstance(val, float):
                    if abs(val) > 1000000:
                        values.append(f"{val:>16,.0f}")
                    elif abs(val) > 1000:
                        values.append(f"{val:>16,.2f}")
                    else:
                        values.append(f"{val:>16.6f}")
                else:
                    values.append(f"{val:>16}")
            
            print(f"   │ {factor:8s} │ {values[0]} │ {values[1]} │ {values[2]} │ {values[3]} │")
        
        print(f"   └──────────┴────────────────┴────────────────┴────────────────┴────────────────┘")
        print(f"   注: 共33个因子 | DMI(3) DXQR(6) ZLCC(5) RSI(3) KDJ(3) CCI(1) ADTM(1) VOL(3) BOLL(5) MACD(3)")

print(f"\n{'='*120}")
print(f"{'展示完成!':^118}")
print(f"{'='*120}")
