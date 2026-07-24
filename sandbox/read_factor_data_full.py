#!/usr/bin/env python3
"""
从60分钟因子缓存中读取股票数据
显示上海和深圳各一个股票，2024年1月和2026年1月第一个交易日的4根60分钟K线和全部33个因子
"""
import polars as pl
from pathlib import Path

FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 选择之前没有验证过的股票
sh_stock = "600036"  # 招商银行 - 上海
sz_stock = "000858"  # 五粮液 - 深圳

# 33个因子列表
factor_columns = [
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

def print_kline_with_all_factors(row):
    """打印完整的K线数据和所有33个因子"""
    dt = row["datetime"]
    time_str = dt.strftime("%H:%M:%S")
    
    # 打印K线数据
    print(f"  ┌─────────────────────────────────────────────────────────────────────────────────────────────┐")
    print(f"  │ 时间: {time_str}")
    print(f"  │ 开盘: {row['open']:.2f} | 最高: {row['high']:.2f} | 最低: {row['low']:.2f} | 收盘: {row['close']:.2f}")
    print(f"  │ 成交量: {row['volume']:,} | 成交额: {row['amount']:,.0f}")
    print(f"  ├─────────────────────────────────────────────────────────────────────────────────────────────┤")
    
    # 分三行打印33个因子
    line1 = "  │ DMI:   "
    for i, factor in enumerate(['pdi', 'mdi', 'adx']):
        if i > 0:
            line1 += " | "
        line1 += f"{factor}={row.get(factor, 0):.4f}"
    
    line2 = "  │ DXQR:  "
    for i, factor in enumerate(['qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd']):
        if i > 0:
            line2 += " | "
        line2 += f"{factor}={row.get(factor, 0):.4f}"
    
    line3 = "  │ ZLCC:  "
    for i, factor in enumerate(['zl1', 'zl2', 'zl3', 'zl6', 'zl12']):
        if i > 0:
            line3 += " | "
        line3 += f"{factor}={row.get(factor, 0):.4f}"
    
    line4 = "  │ RSI:   "
    for i, factor in enumerate(['rsi1', 'rsi2', 'rsi3']):
        if i > 0:
            line4 += " | "
        line4 += f"{factor}={row.get(factor, 0):.4f}"
    
    line5 = "  │ KDJ:   "
    for i, factor in enumerate(['k', 'd', 'j']):
        if i > 0:
            line5 += " | "
        line5 += f"{factor}={row.get(factor, 0):.4f}"
    
    line6 = "  │ CCI:   cci={:.4f} | ADTM: adtm={:.4f}".format(row.get('cci', 0), row.get('adtm', 0))
    
    line7 = "  │ VOL:   "
    for i, factor in enumerate(['vol', 'mavol5', 'mavol35']):
        if i > 0:
            line7 += " | "
        line7 += f"{factor}={row.get(factor, 0):.4f}"
    
    line8 = "  │ BOLL:  "
    for i, factor in enumerate(['mb', 'ub', 'lb', 'band_width', 'bb']):
        if i > 0:
            line8 += " | "
        line8 += f"{factor}={row.get(factor, 0):.4f}"
    
    line9 = "  │ MACD:  "
    for i, factor in enumerate(['dif', 'dea', 'macd']):
        if i > 0:
            line9 += " | "
        line9 += f"{factor}={row.get(factor, 0):.4f}"
    
    print(line1)
    print(line2)
    print(line3)
    print(line4)
    print(line5)
    print(line6)
    print(line7)
    print(line8)
    print(line9)
    print(f"  └─────────────────────────────────────────────────────────────────────────────────────────────┘")

print("=" * 120)
print(f"{'60分钟因子数据展示 - 完整33个因子':^118}")
print("=" * 120)
print(f"\n📊 选择的股票:")
print(f"   上海股票 (SH): {sh_stock} - 招商银行")
print(f"   深圳股票 (SZ): {sz_stock} - 五粮液")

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
        
        print(f"\n   📅 {date_str} ({len(day_data)}根60分钟K线)")
        print(f"   {'-'*116}")
        
        for idx, row in enumerate(day_data.to_dicts()):
            print(f"\n   [{idx+1}] 60分钟K线 (时间: {row['datetime'].strftime('%H:%M:%S')})")
            print_kline_with_all_factors(row)
        
        print(f"\n   {'-'*116}")
        print(f"   因子总数: {len(factor_columns)}个")
        print(f"   因子列表: {', '.join(factor_columns)}")

print(f"\n{'='*120}")
print(f"{'展示完成!':^118}")
print(f"{'='*120}")
