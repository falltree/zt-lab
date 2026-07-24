"""快速验证因子计算的脚本 - 只加载最近2年数据"""
import sys
from pathlib import Path
from datetime import datetime, timedelta

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_factors_for_group

def load_target_data(symbol_list, start_date=None):
    """加载目标股票的数据 - 可以指定起始日期"""
    raw_path = PathGuard.get_raw_path('daily')
    print(f"Loading daily data from {raw_path}")
    
    # 使用 LazyFrame 高效加载和筛选
    lf = pl.scan_parquet(raw_path)
    
    # 筛选目标股票
    lf = lf.filter(pl.col('symbol').is_in(symbol_list))
    
    df = lf.collect()
    print(f"Loaded {len(df)} records")
    
    # 如果指定了起始日期，只保留该日期之后的数据
    if start_date:
        df = df.filter(pl.col('date') >= pl.lit(start_date).str.strptime(pl.Date, '%Y-%m-%d'))
        print(f"Filtered to {len(df)} records after {start_date}")
    
    # 按股票和日期排序
    df = df.sort(['symbol', 'date'])
    
    return df

def display_factors_for_date(df, symbol, date_str):
    """显示指定股票在指定日期的因子"""
    df_stock = df.filter(pl.col('symbol') == symbol)
    df_date = df_stock.filter(pl.col('date') == date_str)
    
    if len(df_date) == 0:
        print(f"\n❌ No data found for {symbol} on {date_str}")
        return
    
    print(f"\n{'='*80}")
    print(f"📊 Factor values for {symbol} on {date_str}")
    print(f"{'='*80}")
    
    # 获取因子列（非原始数据列）
    original_cols = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'symbol_index']
    factor_cols = [col for col in df_date.columns if col not in original_cols]
    
    # 显示原始价格
    row = df_date.select(['open', 'high', 'low', 'close', 'volume', 'amount']).to_dicts()[0]
    print(f"\n📈 Price data:")
    print(f"  Open:   {row['open']:.4f}")
    print(f"  High:   {row['high']:.4f}")
    print(f"  Low:    {row['low']:.4f}")
    print(f"  Close:  {row['close']:.4f}")
    
    # 显示因子值
    print(f"\n🔢 Factor values:")
    factor_row = df_date.select(factor_cols).to_dicts()[0]
    
    # 显示关键因子
    key_factors = [
        'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
        'dif', 'dea', 'macd',
        'pdi', 'mdi', 'adx',
        'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
        'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd'
    ]
    
    print("\n  Key factors:")
    for factor in key_factors:
        if factor in factor_row:
            val = factor_row[factor]
            if val is not None and not (isinstance(val, float) and val != val):
                print(f"    {factor:10s}: {val:16.4f}")
            else:
                print(f"    {factor:10s}: {'NaN':>16s}")
    
    print(f"\n{'='*80}\n")

def main():
    print("="*80)
    print("📊 Quick Factor Verification")
    print("="*80)
    
    # 选择测试股票
    test_symbol = '600000'
    print(f"\nTesting stock: {test_symbol}")
    
    # 只加载2023年之后的数据（足够计算250日因子）
    start_date = '2023-01-01'
    print(f"Loading data from {start_date} onwards")
    
    # 加载数据
    df = load_target_data([test_symbol], start_date)
    
    if len(df) == 0:
        print("❌ No data loaded!")
        return
    
    # 为这只股票计算因子
    print(f"\nCalculating factors for {test_symbol}...")
    df_with_factors = compute_factors_for_group(df)
    
    # 显示可用的日期
    dates = df_with_factors['date'].unique().sort()
    print(f"\nAvailable dates: {dates[0]} to {dates[-1]}")
    
    # 测试日期
    test_dates = ['2025-01-02']
    
    for date_str in test_dates:
        display_factors_for_date(df_with_factors, test_symbol, date_str)
    
    print("✅ Verification complete!")

if __name__ == '__main__':
    main()
