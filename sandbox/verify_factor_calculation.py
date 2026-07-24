"""验证因子计算的脚本"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_factors_for_group

def load_target_data(symbol_list):
    """加载目标股票的数据"""
    raw_path = PathGuard.get_raw_path('daily')
    print(f"Loading daily data from {raw_path}")
    
    # 加载所有日线数据
    df = pl.read_parquet(raw_path)
    print(f"Total records: {len(df)}")
    
    # 筛选目标股票
    df_filtered = df.filter(pl.col('symbol').is_in(symbol_list))
    print(f"Filtered records: {len(df_filtered)}")
    
    # 按股票和日期排序
    df_filtered = df_filtered.sort(['symbol', 'date'])
    
    return df_filtered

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
    print(f"  Volume: {row['volume']:.0f}")
    print(f"  Amount: {row['amount']:.0f}")
    
    # 显示因子值
    print(f"\n🔢 Factor values:")
    factor_row = df_date.select(factor_cols).to_dicts()[0]
    
    # 按因子类型分组显示
    factor_groups = {
        '主力资金': ['zl1', 'zl2', 'zl3', 'zl6', 'zl12'],
        '动向期望': ['qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd'],
        '布林带': ['mb', 'ub', 'lb', 'bb', 'band_width'],
        '移动平均': ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135'],
        '成交量': ['vol', 'mavol5', 'mavol35'],
        'MACD': ['dif', 'dea', 'macd'],
        '动量': ['mtm', 'mtmma'],
        'CCI': ['cci'],
        'DMI': ['pdi', 'mdi', 'adx'],
        'BRAR': ['br', 'ar'],
        'CR': ['cr'],
        'VR': ['vr'],
        'PSY': ['psy'],
        'ADTM': ['adtm'],
        'KDJ': ['k', 'd', 'j'],
        'RSI': ['rsi1', 'rsi2', 'rsi3'],
    }
    
    for group_name, group_factors in factor_groups.items():
        print(f"\n  {group_name}:")
        for factor in group_factors:
            if factor in factor_row:
                val = factor_row[factor]
                if val is not None and not (isinstance(val, float) and val != val):  # not NaN
                    print(f"    {factor:10s}: {val:12.4f}")
                else:
                    print(f"    {factor:10s}: {'NaN':>12s}")
    
    print(f"\n{'='*80}\n")

def main():
    print("="*80)
    print("📊 Factor Calculation Verification")
    print("="*80)
    
    # 选择测试股票
    test_symbol = '600000'
    print(f"\nTesting stock: {test_symbol}")
    
    # 加载数据
    df = load_target_data([test_symbol])
    
    if len(df) == 0:
        print("❌ No data loaded!")
        return
    
    # 为这只股票计算因子
    print(f"\nCalculating factors for {test_symbol}...")
    df_with_factors = compute_factors_for_group(df)
    
    # 显示可用的日期
    dates = df_with_factors['date'].unique().sort()
    print(f"\nAvailable dates: {dates[0]} to {dates[-1]}")
    print(f"Total dates: {len(dates)}")
    
    # 选择几个日期进行验证
    test_dates = ['2025-01-02', '2025-01-03', '2025-01-06']
    
    for date_str in test_dates:
        display_factors_for_date(df_with_factors, test_symbol, date_str)
    
    print("✅ Verification complete!")

if __name__ == '__main__':
    main()
