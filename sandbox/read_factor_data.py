#!/usr/bin/env python3
"""
从60分钟因子缓存中读取股票数据
显示上海和深圳各一个股票，2024年1月和2026年1月第一个交易日的4根60分钟K线和33个因子
"""
import polars as pl
from pathlib import Path

FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 选择之前没有验证过的股票
sh_stock = "600036"  # 招商银行 - 上海
sz_stock = "000858"  # 五粮液 - 深圳

print("=" * 120)
print(f"{'60分钟因子数据展示':^118}")
print("=" * 120)
print(f"\n📊 选择的股票:")
print(f"   上海股票 (SH): {sh_stock} - 招商银行")
print(f"   深圳股票 (SZ): {sz_stock} - 五粮液")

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

# 读取因子数据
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

# 获取当月第一个交易日
def get_first_trading_day(df, year, month):
    filtered = df.filter(
        (df["datetime"].dt.year() == year) & 
        (df["datetime"].dt.month() == month)
    )
    
    if len(filtered) == 0:
        return None
    
    first_date = filtered["datetime"][0].date()
    return filtered.filter(filtered["datetime"].dt.date() == first_date)

# 显示数据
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
        
        # 显示表头
        print(f"   {'时间':<18s} {'开盘':>8s} {'最高':>8s} {'最低':>8s} {'收盘':>8s} {'成交量':>10s} {'成交额':>12s} | ", end="")
        print(f"{'因子值(部分)':<60s}")
        print(f"   {'-'*116}")
        
        # 显示每根K线
        for row in day_data.to_dicts():
            dt = row["datetime"]
            time_str = dt.strftime("%H:%M:%S")
            
            # K线数据
            kline_str = f"   {time_str:<18s} {row['open']:>8.2f} {row['high']:>8.2f} {row['low']:>8.2f} {row['close']:>8.2f} {row['volume']:>10,.0f} {row['amount']:>12,.0f} | "
            
            # 因子值（显示前6个）
            factor_str = ""
            for i, factor in enumerate(factor_columns[:6]):
                if i > 0:
                    factor_str += ", "
                val = row.get(factor, "N/A")
                if isinstance(val, float):
                    factor_str += f"{factor}={val:.3f}"
                else:
                    factor_str += f"{factor}=N/A"
            
            print(kline_str + factor_str)
        
        # 显示剩余因子统计
        print(f"   {'-'*116}")
        print(f"   完整因子列表: {', '.join(factor_columns)}")
        print(f"   因子总数: {len(factor_columns)}个")

print(f"\n{'='*120}")
print(f"{'展示完成!':^118}")
print(f"{'='*120}")
