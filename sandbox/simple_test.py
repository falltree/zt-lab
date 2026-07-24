"""简单的因子计算测试脚本"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from engines.factors_46 import compute_factors_for_group

def main():
    print("="*80)
    print("📊 Simple Factor Test")
    print("="*80)
    
    test_symbol = '600000'
    
    # 1. 先查看 raw 数据的结构
    raw_path = PathGuard.get_raw_path('daily')
    print(f"\nLoading data for {test_symbol}...")
    
    # 直接加载所有数据，然后筛选
    df = pl.read_parquet(raw_path)
    df = df.filter(pl.col('symbol') == test_symbol)
    df = df.sort(['symbol', 'date'])
    
    print(f"Loaded {len(df)} records for {test_symbol}")
    print(f"Date range: {df['date'][0]} to {df['date'][-1]}")
    
    # 2. 计算因子
    print(f"\nCalculating factors...")
    df_factors = compute_factors_for_group(df)
    
    # 3. 查看结果
    print(f"\nResult columns: {list(df_factors.columns)}")
    
    # 4. 保存结果以便检查
    output_path = PathGuard.get_sandbox_path() / 'test_output.parquet'
    df_factors.write_parquet(output_path)
    print(f"\nSaved to {output_path}")
    
    # 5. 找到 2025-01-02 的数据
    target_date = pl.lit('2025-01-02').str.strptime(pl.Date, '%Y-%m-%d')
    df_target = df_factors.filter(pl.col('date') == target_date)
    
    if len(df_target) > 0:
        print(f"\n✅ Found data for 2025-01-02!")
        
        # 打印价格
        row = df_target.to_dicts()[0]
        print(f"\nPrice: O={row['open']:.2f} H={row['high']:.2f} L={row['low']:.2f} C={row['close']:.2f}")
        
        # 打印关键因子
        print(f"\nKey factors:")
        factor_names = ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135', 
                       'dif', 'dea', 'macd', 'adx', 'zl12']
        for name in factor_names:
            if name in row:
                val = row[name]
                if val is not None and not (isinstance(val, float) and val != val):
                    print(f"  {name:10s}: {val:12.4f}")
                else:
                    print(f"  {name:10s}: NaN")
    else:
        print(f"\n❌ No data found for 2025-01-02")
        print(f"Available dates near target:")
        dates = df_factors['date'].unique().sort()
        idx = dates.search_sorted(target_date)
        for i in range(max(0, idx-5), min(len(dates), idx+5)):
            print(f"  {dates[i]}")
    
    print("\n✅ Done!")

if __name__ == '__main__':
    main()
