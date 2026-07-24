"""直接从因子缓存中查看数据"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl

# 加载因子缓存
factor_path = PathGuard.get_factor_path('daily')
print(f"Loading from {factor_path}")
df = pl.read_parquet(factor_path)

print(f"\nTotal records: {len(df)}")
print(f"Columns: {list(df.columns)}")

# 查找目标股票
target_symbols = ['600000', '000001']
target_dates = ['2025-01-02', '2026-01-05']

for symbol in target_symbols:
    df_symbol = df.filter(pl.col('symbol') == symbol)
    print(f"\n{'='*80}")
    print(f"Symbol: {symbol}")
    print(f"Records: {len(df_symbol)}")
    
    for date_str in target_dates:
        date_val = pl.lit(date_str).str.strptime(pl.Date, '%Y-%m-%d')
        df_date = df_symbol.filter(pl.col('date') == date_val)
        if len(df_date) > 0:
            print(f"\nDate: {date_str}")
            row = df_date.to_dicts()[0]
            print(f"  Open:  {row['open']:.4f}")
            print(f"  High:  {row['high']:.4f}")
            print(f"  Low:   {row['low']:.4f}")
            print(f"  Close: {row['close']:.4f}")
            
            # 显示关键因子
            key_factors = ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
                          'dif', 'dea', 'macd', 'pdi', 'mdi', 'adx',
                          'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
                          'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd']
            print(f"\n  Key factors:")
            for f in key_factors:
                val = row.get(f)
                if val is not None and not (isinstance(val, float) and val != val):
                    print(f"    {f:8s}: {val:12.4f}")
                else:
                    print(f"    {f:8s}: {'NaN':>12s}")
        else:
            print(f"\nDate: {date_str} - NO DATA")
            
            # 显示附近日期
            if len(df_date) == 0:
                dates = df_symbol['date'].unique().sort()
                idx = dates.search_sorted(date_val)
                nearby = []
                for i in range(max(0, idx-3), min(len(dates), idx+4)):
                    nearby.append(str(dates[i]))
                print(f"  Nearby dates: {', '.join(nearby)}")
