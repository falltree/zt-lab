
import sys
sys.path.insert(0, '.')
import polars as pl

file_path = "storage/factors/min60/year=2026/month=04/data.parquet"
df = pl.read_parquet(file_path)

target_stock_code = "300595"
df_target = df.filter(
    (pl.col('stock_code') == target_stock_code) & 
    (pl.col('datetime').dt.date() == pl.date(2026,4,28))
)

print("="*80)
print("📊 股票 300595 - 2026-04-28 完整因子数据")
print("="*80)
print()

factor_cols = [
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12', 
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd', 
    'mb', 'ub', 'lb', 'bb', 'band_width',
    'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135', 
    'vol', 'mavol5', 'mavol35', 
    'dif', 'dea', 'macd', 
    'mtm', 'mtmma', 
    'cci', 'pdi', 'mdi', 'adx', 
    'br', 'ar', 'cr', 'vr', 'psy', 'adtm', 
    'k', 'd', 'j', 'rsi1', 'rsi2', 'rsi3'
]

for idx, row in enumerate(df_target.rows(named=True), 1):
    print(f"\n{'='*80}")
    print(f"第 {idx} 个60分钟：")
    print(f"  时间：{row['datetime']}")
    print(f"  价格：开={row['open']:.2f} 高={row['high']:.2f} 低={row['low']:.2f} 收={row['close']:.2f}")
    print(f"  成交量：{row['volume']:.0f}")
    print()
    
    for f in factor_cols:
        val = row[f]
        if isinstance(val, float):
            print(f"  {f:10} : {val:12.6f}")
        else:
            print(f"  {f:10} : {val}")

print(f"\n{'='*80}")
print(f"✅ 共 {len(df_target)} 个60分钟，46个因子完整！")
