
"""
验证ADX修复
"""
import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.tdx import tdx_sma, tdx_ma, tdx_sum, tdx_ref
from engines.factors.validated.dmi.dmi import compute_dmi_single

print("=" * 80)
print("验证ADX修复")
print("=" * 80)

# 加载60分钟原始数据（2025年和2026年）
print("加载原始数据...")
df_list = []
for year in range(2025, 2027):
    for month in range(1, 13):
        raw_path = PathGuard.get_raw_path('min60', year, month)
        if raw_path.exists():
            df = pl.read_parquet(raw_path / 'data.parquet')
            df_list.append(df)

if not df_list:
    print("没有找到原始数据")
    exit(1)

df = pl.concat(df_list)
print(f"原始数据行数: {len(df):,}")

# 筛选 600172
df = df.filter(pl.col('symbol') == '600172')
df = df.sort('datetime')
print(f"600172数据行数: {len(df):,}")

# 计算因子
print("\n计算因子...")
high_arr = df['high'].to_numpy()
low_arr = df['low'].to_numpy()
close_arr = df['close'].to_numpy()
pdi, mdi, adx = compute_dmi_single(high_arr, low_arr, close_arr)

# 筛选2026-01-05的结果
print("\n筛选 2026-01-05 结果...")
df = df.with_columns([
    pl.Series('pdi', pdi),
    pl.Series('mdi', mdi),
    pl.Series('adx', adx),
])
df_target = df.filter(
    pl.col('datetime').dt.date() == pl.date(2026, 1, 5)
)

print("\n计算结果：")
for row in df_target.iter_rows(named=True):
    dt = row['datetime']
    p = row['pdi']
    m = row['mdi']
    a = row['adx']
    print(f"{dt}: PDI={p:.2f}, MDI={m:.2f}, ADX={a:.2f}")

print("\n预期值：")
print("10:30:  ADX=92.23")
print("11:30:  ADX=86.36")
print("14:00:  ADX=79.55")
print("15:00:  ADX=72.14")
