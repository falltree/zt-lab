
"""直接计算并显示因子数值（只加载目标股票数据）"""
import sys
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl
import numpy as np
from engines.factors_46 import compute_all_factors

print("=" * 80)
print("加载并计算因子数据")
print("=" * 80)

# 加载数据 - 只加载目标股票
target_symbols = ['600000', '000001']

def load_target_data(symbols):
    raw_path = PathGuard.get_raw_path('daily')
    dfs = []
    for year_dir in sorted(raw_path.glob('year=*')):
        for month_dir in sorted(year_dir.glob('month=*')):
            data_file = month_dir / 'data.parquet'
            if data_file.exists():
                df_month = pl.read_parquet(data_file)
                df_month = df_month.filter(pl.col('symbol').is_in(symbols))
                if len(df_month) > 0:
                    dfs.append(df_month)
    return pl.concat(dfs, rechunk=True) if dfs else None

df = load_target_data(target_symbols)
print(f"\n加载原始数据: {len(df)} 条记录")

# 计算所有因子
df_factors = compute_all_factors(df)
print(f"计算后数据: {len(df_factors)} 条记录")

# 选择两只股票
target_dates = [date(2025, 1, 2), date(2026, 1, 5)]

for symbol in target_symbols:
    for target_date in target_dates:
        df_filtered = df_factors.filter(
            (pl.col('symbol') == symbol) &
            (pl.col('date') == target_date)
        )
        
        print(f"\n{'=' * 80}")
        print(f"股票: {symbol}")
        print(f"日期: {target_date}")
        print(f"{'=' * 80}")
        
        if len(df_filtered) == 0:
            print("无数据")
            continue
        
        row = df_filtered.to_dicts()[0]
        
        print(f"\n基础数据:")
        print(f"  open:  {row['open']:.4f}")
        print(f"  high:  {row['high']:.4f}")
        print(f"  low:   {row['low']:.4f}")
        print(f"  close: {row['close']:.4f}")
        print(f"  vol:   {row['volume']:.0f}")
        print(f"  amount:{row['amount']:.0f}")
        
        factor_names = [
            'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
            'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
            'mb', 'ub', 'lb', 'bb', 'band_width',
            'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
            'vol', 'mavol5', 'mavol35',
            'dif', 'dea', 'macd',
            'mtm', 'mtmma',
            'cci',
            'pdi', 'mdi', 'adx',
            'br', 'ar',
            'cr',
            'vr',
            'psy',
            'adtm',
            'k', 'd', 'j',
            'rsi1', 'rsi2', 'rsi3'
        ]
        
        print(f"\n{'=' * 80}")
        print("完整 46 个因子数值:")
        print(f"{'=' * 80}")
        
        for i, factor in enumerate(factor_names, 1):
            if factor in row and not (isinstance(row[factor], float) and np.isnan(row[factor])):
                val = row[factor]
                if isinstance(val, float):
                    print(f"{i:2d}. {factor:12s} = {val:12.6f}")
                else:
                    print(f"{i:2d}. {factor:12s} = {val}")
            else:
                print(f"{i:2d}. {factor:12s} = NaN")

