#!/usr/bin/env python3
"""
显示60分钟因子缓存数据
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.path_guard import PathGuard
import polars as pl
from datetime import datetime

def load_min60_factors():
    """加载所有60分钟因子数据"""
    factor_path = PathGuard.get_factor_path('min60')
    
    dfs = []
    for year_dir in sorted(factor_path.glob('year=*')):
        for month_dir in sorted(year_dir.glob('month=*')):
            parquet_files = list(month_dir.glob('*.parquet'))
            for file in parquet_files:
                try:
                    df = PathGuard.read_parquet(file)
                    dfs.append(df)
                except Exception as e:
                    print(f"Error reading {file}: {e}")
    
    if not dfs:
        print("找不到60分钟因子数据")
        return None
    
    return pl.concat(dfs)

def get_new_symbols(df):
    """获取两个之前没验证过的股票：上海、深圳各一个"""
    # 之前验证过的股票：601398, 600519, 000858, 000001, 603150, 000799
    excluded_symbols = {'601398', '600519', '000858', '000001', '603150', '000799'}
    
    all_symbols = df['symbol'].unique().to_list()
    
    # 找上海的股票（6开头）
    sh_symbol = None
    for symbol in sorted(all_symbols):
        if symbol.startswith('6') and symbol not in excluded_symbols:
            sh_symbol = symbol
            break
    
    # 找深圳的股票（0开头）
    sz_symbol = None
    for symbol in sorted(all_symbols):
        if symbol.startswith('0') and symbol not in excluded_symbols:
            sz_symbol = symbol
            break
    
    return sh_symbol, sz_symbol

def get_data_for_date(df, symbol, target_date_str):
    """获取指定股票、指定日期的数据"""
    # 过滤指定股票
    symbol_df = df.filter(pl.col('symbol') == symbol)
    
    if len(symbol_df) == 0:
        print(f"找不到股票 {symbol} 的数据")
        return None
    
    # 过滤指定日期
    # 假设datetime列已经是datetime类型
    symbol_df = symbol_df.with_columns([
        pl.col('datetime').dt.date().alias('date')
    ])
    
    target_date = datetime.strptime(target_date_str, '%Y-%m-%d').date()
    date_df = symbol_df.filter(pl.col('date') == target_date)
    
    if len(date_df) == 0:
        print(f"股票 {symbol} 在 {target_date_str} 没有数据")
        return None
    
    # 按时间排序
    return date_df.sort('datetime')

def display_factors_table(df, symbol, date_str):
    """以表格形式显示因子数据"""
    print(f"\n{'='*80}")
    print(f"股票: {symbol} | 日期: {date_str}")
    print(f"{'='*80}")
    
    # 因子列（排除基础列）
    base_cols = ['symbol', 'open', 'high', 'low', 'close', 'volume', 'amount', 'datetime', 'year', 'month', 'date']
    factor_cols = [c for c in df.columns if c not in base_cols]
    
    # 时间点列
    times = df['datetime'].to_list()
    time_labels = [t.strftime('%H:%M') for t in times]
    
    # 打印表头
    print(f"{'因子名称':<15} | {time_labels[0]:<15} | {time_labels[1]:<15} | {time_labels[2]:<15} | {time_labels[3]:<15}")
    print("-" * 80)
    
    # 打印每个因子的值
    for factor in factor_cols:
        values = df[factor].to_list()
        print(f"{factor:<15} | ", end="")
        for val in values:
            if isinstance(val, float):
                print(f"{val:<15.6f} | ", end="")
            else:
                print(f"{val:<15} | ", end="")
        print()

def main():
    # 加载数据
    print("正在加载60分钟因子数据...")
    df = load_min60_factors()
    if df is None:
        return
    
    print(f"数据加载完成: {len(df)} 条记录")
    
    # 获取两个新股票
    sh_symbol, sz_symbol = get_new_symbols(df)
    print(f"\n选择的股票:")
    print(f"  上海: {sh_symbol}")
    print(f"  深圳: {sz_symbol}")
    
    # 要显示的日期
    dates_to_check = ['2026-01-05', '2026-05-08']
    
    # 显示每个股票每个日期的数据
    for symbol in [sh_symbol, sz_symbol]:
        for date_str in dates_to_check:
            data_df = get_data_for_date(df, symbol, date_str)
            if data_df is not None:
                display_factors_table(data_df, symbol, date_str)

if __name__ == "__main__":
    main()
