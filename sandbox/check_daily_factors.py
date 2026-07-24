#!/usr/bin/env python3
"""
检查日线因子缓存数据
显示指定股票在指定日期的全部因子值
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.path_guard import PathGuard
import polars as pl
from datetime import datetime

def load_daily_factors():
    """加载日线因子数据"""
    factor_path = PathGuard.get_factor_path("daily")
    
    if not factor_path.exists():
        print(f"Factor directory not found: {factor_path}")
        return None
    
    # 读取所有分区
    dfs = []
    for year_dir in sorted(factor_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            parquet_files = list(month_dir.glob("*.parquet"))
            for file in parquet_files:
                try:
                    df = PathGuard.read_parquet(file)
                    dfs.append(df)
                except Exception as e:
                    print(f"Error reading {file}: {e}")
    
    if not dfs:
        print("No factor data found")
        return None
    
    return pl.concat(dfs)

def get_first_trading_day(df, symbol, year, month):
    """获取指定股票、年月的第一个交易日"""
    # 转换date为日期格式
    df = df.with_columns([
        pl.col("date").cast(pl.Datetime).alias("date_dt")
    ])
    
    # 筛选该股票该年月的数据
    month_data = df.filter(
        (pl.col("symbol") == symbol) & 
        (pl.col("date_dt").dt.year() == year) & 
        (pl.col("date_dt").dt.month() == month)
    )
    
    if len(month_data) == 0:
        return None
    
    # 获取第一个交易日
    first_day = month_data.sort("date_dt").head(1).to_dicts()[0]
    return first_day

def main():
    print("="*80)
    print("日线因子缓存数据检查")
    print("="*80)
    
    # 加载数据
    print("\n加载日线因子数据...")
    df = load_daily_factors()
    if df is None:
        return
    
    print(f"数据加载完成，共 {len(df)} 条记录")
    print(f"列名: {df.columns}")
    
    # 获取所有股票
    all_symbols = df["symbol"].unique().to_list()
    print(f"\n共有 {len(all_symbols)} 只股票")
    
    # 选择上海和深圳各一个股票（避免之前用过的）
    # 之前用过的: 601398, 600519, 000858, 000001
    sh_symbols = [s for s in all_symbols if s.startswith('6') and s not in ['601398', '600519']]
    sz_symbols = [s for s in all_symbols if s.startswith('0') and s not in ['000858', '000001']]
    
    if not sh_symbols or not sz_symbols:
        print("没有找到符合条件的股票")
        return
    
    sh_symbol = sh_symbols[0]
    sz_symbol = sz_symbols[0]
    
    print(f"\n选择的股票:")
    print(f"  上海: {sh_symbol}")
    print(f"  深圳: {sz_symbol}")
    
    # 定义需要检查的日期
    check_dates = [
        (2023, 1),
        (2026, 1)
    ]
    
    # 因子列（排除基础列）
    base_cols = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'year', 'month']
    factor_cols = [c for c in df.columns if c not in base_cols]
    print(f"\n因子数量: {len(factor_cols)}")
    print(f"因子列表: {factor_cols}")
    
    # 显示结果
    for symbol in [sh_symbol, sz_symbol]:
        print(f"\n{'='*80}")
        print(f"股票: {symbol}")
        print(f"{'='*80}")
        
        for year, month in check_dates:
            first_day = get_first_trading_day(df, symbol, year, month)
            if first_day is None:
                print(f"\n{year}年{month}月: 无数据")
                continue
            
            date_val = first_day['date']
            if hasattr(date_val, 'strftime'):
                date_str = date_val.strftime('%Y%m%d')
            else:
                date_str = str(date_val)
            print(f"\n{year}年{month}月第一个交易日: {date_str}")
            print(f"{'='*40}")
            
            # 准备表格数据
            print(f"{'因子名称':<15} {'因子值':<20}")
            print("-"*35)
            for factor in factor_cols:
                val = first_day[factor]
                if isinstance(val, float):
                    print(f"{factor:<15} {val:<20.6f}")
                else:
                    print(f"{factor:<15} {val:<20}")

if __name__ == "__main__":
    main()
