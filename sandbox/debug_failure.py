#!/usr/bin/env python3
"""
调试不一致的问题
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard


def load_symbol_data(symbol):
    """加载单个股票的5分钟原始数据"""
    import glob
    
    # 找到通达信5分钟文件
    tdx_path = Path("/home/falltree/tdxraw/5min")
    
    # 查找以SH#或SZ#或BJ#开头的文件
    files = list(tdx_path.glob(f"*#{symbol}.txt")) + list(tdx_path.glob(f"{symbol}.txt"))
    
    if not files:
        print(f"找不到 {symbol} 的原始文件")
        return None
    
    file_path = files[0]
    print(f"使用文件: {file_path}")
    
    # 读取5分钟数据
    datetimes = []
    opens = []
    highs = []
    lows = []
    closes = []
    volumes = []
    amounts = []
    
    with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
        lines = f.readlines()
    
    data_lines = lines[2:]
    for line in data_lines:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split('\t')
        if len(parts) >= 8:
            try:
                date_str = parts[0]
                time_str = parts[1].strip().zfill(4)
                hour = int(time_str[:2])
                minute = int(time_str[2:4])
                datetime_str = f"{date_str} {hour:02d}:{minute:02d}:00"
                
                datetimes.append(datetime_str)
                opens.append(float(parts[2]))
                highs.append(float(parts[3]))
                lows.append(float(parts[4]))
                closes.append(float(parts[5]))
                volumes.append(int(parts[6]))
                amounts.append(float(parts[7]))
            except:
                continue
    
    df = pl.DataFrame({
        'datetime': datetimes,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': volumes,
        'amount': amounts
    })
    
    df = df.with_columns([
        pl.col('datetime').str.to_datetime('%Y/%m/%d %H:%M:%S')
    ])
    
    return df


def debug_symbol(symbol, check_date):
    """调试单个股票"""
    print("=" * 80)
    print(f"调试 {symbol} 在 {check_date}")
    print("=" * 80)
    
    # 1. 加载原始5分钟数据
    print("\n1. 加载原始5分钟数据...")
    min5_df = load_symbol_data(symbol)
    if min5_df is None:
        return
    
    # 过滤指定日期的数据
    min5_df = min5_df.with_columns(
        pl.col('datetime').dt.date().alias('date')
    )
    
    target_date = pl.lit(check_date).str.strptime(pl.Date, '%Y-%m-%d')
    day_data = min5_df.filter(pl.col('date') == target_date).sort('datetime')
    
    print(f"当天5分钟数据行数: {len(day_data)}")
    if len(day_data) == 0:
        print("没有当天数据")
        return
    
    print("\n5分钟原始数据:")
    print(day_data)
    
    # 2. 显示我们的转换逻辑
    print("\n2. 应用转换逻辑:")
    print("时间段定义:")
    print("  09:35-10:30 -> session 0")
    print("  10:35-11:30 -> session 1")
    print("  13:05-14:00 -> session 2")
    print("  14:05-15:00 -> session 3")
    
    # 分配session
    day_data = day_data.with_columns([
        pl.col('datetime').dt.hour().alias('hour'),
        pl.col('datetime').dt.minute().alias('minute'),
    ])
    
    day_data = day_data.with_columns(
        pl.when(
            (pl.col('hour') == 9) & (pl.col('minute') >= 35) |
            (pl.col('hour') == 10) & (pl.col('minute') <= 30)
        ).then(0)
        .when(
            (pl.col('hour') == 10) & (pl.col('minute') >= 35) |
            (pl.col('hour') == 11) & (pl.col('minute') <= 30)
        ).then(1)
        .when(
            (pl.col('hour') == 13) & (pl.col('minute') >= 5) |
            (pl.col('hour') == 14) & (pl.col('minute') <= 0)
        ).then(2)
        .when(
            (pl.col('hour') == 14) & (pl.col('minute') >= 5) |
            (pl.col('hour') == 15) & (pl.col('minute') <= 0)
        ).then(3)
        .otherwise(None)
        .alias('session')
    )
    
    print("\n带session的数据:")
    print(day_data.select(['datetime', 'open', 'high', 'low', 'close', 'session']))
    
    # 显示过滤后的有效数据
    filtered = day_data.filter(pl.col('session').is_not_null())
    print(f"\n过滤有效session后: {len(filtered)} 行")
    
    # 3. 加载存储的min60数据
    print("\n3. 加载存储的min60数据...")
    min60_path = PathGuard.get_raw_path('min60')
    min60_df = None
    
    for year_dir in sorted(min60_path.glob('year=*')):
        for month_dir in sorted(year_dir.glob('month=*')):
            data_file = month_dir / 'data.parquet'
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col('symbol') == symbol)
                if len(df) > 0:
                    min60_df = df
                    break
        if min60_df is not None:
            break
    
    if min60_df is not None:
        min60_df = min60_df.with_columns(
            pl.col('datetime').dt.date().alias('date')
        )
        min60_day = min60_df.filter(pl.col('date') == target_date).sort('datetime')
        print(f"\n当天min60数据:")
        print(min60_day)
    
    # 4. 加载日线数据
    print("\n4. 加载日线数据...")
    daily_path = PathGuard.get_raw_path('daily')
    daily_df = None
    
    for year_dir in sorted(daily_path.glob('year=*')):
        for month_dir in sorted(year_dir.glob('month=*')):
            data_file = month_dir / 'data.parquet'
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col('symbol') == symbol)
                if len(df) > 0:
                    daily_df = df
                    break
        if daily_df is not None:
            break
    
    if daily_df is not None:
        daily_day = daily_df.filter(pl.col('date') == target_date)
        print(f"\n当天日线数据:")
        print(daily_day)
    
    print("\n" + "=" * 80)


def main():
    # 调试几个失败的例子
    debug_symbol('000938', '2025-06-23')
    debug_symbol('002692', '2022-07-07')


if __name__ == "__main__":
    main()

