#!/usr/bin/env python3
"""
从日线和60分钟因子缓存中读取数据并展示
"""
import polars as pl
from pathlib import Path

DAILY_FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/daily")
MIN60_FACTOR_PATH = Path("/home/falltree/zt-lab/storage/factors/min60")

# 33个因子列表
FACTOR_LIST = [
    'pdi', 'mdi', 'adx',           # DMI (3)
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',  # DXQR (6)
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12',  # ZLCC (5)
    'rsi1', 'rsi2', 'rsi3',       # RSI (3)
    'k', 'd', 'j',                # KDJ (3)
    'cci',                        # CCI (1)
    'adtm',                       # ADTM (1)
    'vol', 'mavol5', 'mavol35',   # VOL (3)
    'mb', 'ub', 'lb', 'band_width', 'bb',  # BOLL (5)
    'dif', 'dea', 'macd'          # MACD (3)
]

def load_daily_factor_data(symbol):
    """加载日线因子数据"""
    all_dfs = []
    for year_dir in sorted(DAILY_FACTOR_PATH.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            f = month_dir / "data.parquet"
            if f.exists():
                df = pl.read_parquet(f)
                df = df.filter(df["symbol"] == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    return pl.concat(all_dfs).sort("date")

def load_min60_factor_data(symbol):
    """加载60分钟因子数据"""
    all_dfs = []
    for year_dir in sorted(MIN60_FACTOR_PATH.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            f = month_dir / "data.parquet"
            if f.exists():
                df = pl.read_parquet(f)
                df = df.filter(df["symbol"] == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    return pl.concat(all_dfs).sort("datetime")

def get_first_trading_day_daily(df, year, month):
    """获取日线第一个交易日数据"""
    filtered = df.filter(
        (df["date"].dt.year() == year) & 
        (df["date"].dt.month() == month)
    )
    
    if len(filtered) == 0:
        return None
    
    first_date = filtered["date"][0]
    return filtered.filter(filtered["date"] == first_date).to_dicts()[0]

def get_first_trading_day_min60(df, year, month):
    """获取60分钟第一个交易日所有K线数据"""
    filtered = df.filter(
        (df["datetime"].dt.year() == year) & 
        (df["datetime"].dt.month() == month)
    )
    
    if len(filtered) == 0:
        return None
    
    first_date = filtered["datetime"][0].date()
    day_data = filtered.filter(filtered["datetime"].dt.date() == first_date)
    return day_data.sort("datetime").to_dicts()

def print_daily_factor_table(stock_name, symbol, data_2023, data_2026):
    """打印日线因子表格"""
    print(f"\n{'='*90}")
    print(f"{'股票：'}{symbol} ({stock_name})".center(88))
    print(f"{'='*90}")
    
    # 获取日期
    date_2023 = data_2023["date"].strftime("%Y-%m-%d") if data_2023 else "N/A"
    date_2026 = data_2026["date"].strftime("%Y-%m-%d") if data_2026 else "N/A"
    
    print(f"\n{'因子':<12} {'2023-01':>18} {'2026-01':>18}")
    print(f"{'':<12} {date_2023:>18} {date_2026:>18}")
    print(f"{'-'*90}")
    
    for factor in FACTOR_LIST:
        val_2023 = data_2023.get(factor, "N/A") if data_2023 else "N/A"
        val_2026 = data_2026.get(factor, "N/A") if data_2026 else "N/A"
        
        if isinstance(val_2023, float):
            if abs(val_2023) > 1000000:
                str_2023 = f"{val_2023:>18,.0f}"
            else:
                str_2023 = f"{val_2023:>18.6f}"
        else:
            str_2023 = f"{val_2023:>18}"
        
        if isinstance(val_2026, float):
            if abs(val_2026) > 1000000:
                str_2026 = f"{val_2026:>18,.0f}"
            else:
                str_2026 = f"{val_2026:>18.6f}"
        else:
            str_2026 = f"{val_2026:>18}"
        
        print(f"{factor:<12} {str_2023} {str_2026}")

def print_min60_factor_table(stock_name, symbol, data_2025, data_2026):
    """打印60分钟因子表格"""
    for year, klines in [(2025, data_2025), (2026, data_2026)]:
        if not klines:
            continue
        
        date_str = klines[0]["datetime"].strftime("%Y-%m-%d")
        times = [k["datetime"].strftime("%H:%M") for k in klines]
        
        print(f"\n{'='*120}")
        print(f"{'股票：'}{symbol} ({stock_name}) - {year}年1月 - {date_str}".center(118))
        print(f"{'='*120}")
        
        # 打印表头
        print(f"\n{'因子':<12} {times[0]:>14} {times[1]:>14} {times[2]:>14} {times[3]:>14}")
        print(f"{'-'*120}")
        
        for factor in FACTOR_LIST:
            row_str = f"{factor:<12}"
            for kline in klines:
                val = kline.get(factor, "N/A")
                if isinstance(val, float):
                    if abs(val) > 1000000:
                        row_str += f" {val:>14,.0f}"
                    else:
                        row_str += f" {val:>14.6f}"
                else:
                    row_str += f" {val:>14}"
            print(row_str)

def main():
    print("="*90)
    print("日线和60分钟因子数据展示".center(88))
    print("="*90)
    
    # ==================== 日线数据 ====================
    print(f"\n\n{'='*90}")
    print("【第一部分：日线因子数据】".center(88))
    print(f"{'='*90}")
    
    # 上海股票：浦发银行
    sh_stock_daily = "600000"
    print(f"\n正在加载日线数据：{sh_stock_daily}")
    sh_df_daily = load_daily_factor_data(sh_stock_daily)
    
    if sh_df_daily is None:
        print(f"未找到 {sh_stock_daily} 的日线因子数据")
    else:
        sh_data_2023 = get_first_trading_day_daily(sh_df_daily, 2023, 1)
        sh_data_2026 = get_first_trading_day_daily(sh_df_daily, 2026, 1)
        print_daily_factor_table("浦发银行", sh_stock_daily, sh_data_2023, sh_data_2026)
    
    # 深圳股票：平安银行
    sz_stock_daily = "000001"
    print(f"\n正在加载日线数据：{sz_stock_daily}")
    sz_df_daily = load_daily_factor_data(sz_stock_daily)
    
    if sz_df_daily is None:
        print(f"未找到 {sz_stock_daily} 的日线因子数据")
    else:
        sz_data_2023 = get_first_trading_day_daily(sz_df_daily, 2023, 1)
        sz_data_2026 = get_first_trading_day_daily(sz_df_daily, 2026, 1)
        print_daily_factor_table("平安银行", sz_stock_daily, sz_data_2023, sz_data_2026)
    
    # ==================== 60分钟数据 ====================
    print(f"\n\n{'='*120}")
    print("【第二部分：60分钟因子数据】".center(118))
    print(f"{'='*120}")
    
    # 上海股票：招商银行
    sh_stock_min60 = "600036"
    print(f"\n正在加载60分钟数据：{sh_stock_min60}")
    sh_df_min60 = load_min60_factor_data(sh_stock_min60)
    
    if sh_df_min60 is None:
        print(f"未找到 {sh_stock_min60} 的60分钟因子数据")
    else:
        sh_data_2025 = get_first_trading_day_min60(sh_df_min60, 2025, 1)
        sh_data_2026 = get_first_trading_day_min60(sh_df_min60, 2026, 1)
        print_min60_factor_table("招商银行", sh_stock_min60, sh_data_2025, sh_data_2026)
    
    # 深圳股票：万科A
    sz_stock_min60 = "000002"
    print(f"\n正在加载60分钟数据：{sz_stock_min60}")
    sz_df_min60 = load_min60_factor_data(sz_stock_min60)
    
    if sz_df_min60 is None:
        print(f"未找到 {sz_stock_min60} 的60分钟因子数据")
    else:
        sz_data_2025 = get_first_trading_day_min60(sz_df_min60, 2025, 1)
        sz_data_2026 = get_first_trading_day_min60(sz_df_min60, 2026, 1)
        print_min60_factor_table("万科A", sz_stock_min60, sz_data_2025, sz_data_2026)
    
    print(f"\n\n{'='*120}")
    print("所有数据展示完成！".center(118))
    print(f"{'='*120}")

if __name__ == "__main__":
    main()
