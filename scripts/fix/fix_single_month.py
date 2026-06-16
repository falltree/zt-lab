
import sys
import os
sys.path.insert(0, '.')
import polars as pl
from utils.config import load_config
from engines.symbol_map_manager import SymbolMapManager

print("="*80)
print("✅ 单独修复 min60 2025年10月")
print("="*80)

config = load_config()
symbol_manager = SymbolMapManager(config)

f = "storage/factors/min60/year=2025/month=10/data.parquet"

print(f"\n处理: {f}")

df = pl.read_parquet(f)

null_count = df['symbol_index'].is_null().sum()
print(f"  当前 null count：{null_count} / {len(df)}")

# 从stock_code修复symbol_index
stock_codes = df['stock_code'].to_list()
symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
new_nulls = sum(1 for x in symbol_indices if x is None)
print(f"  生成后的 null count：{new_nulls}")

df_new = df.drop('symbol_index')
df_new = df_new.with_columns(pl.Series('symbol_index', symbol_indices).cast(pl.Int32))

col_order = [c for c in df.columns]
new_cols = []
for col in col_order:
    if col == 'symbol_index':
        new_cols.append('symbol_index')
    elif col in df_new.columns:
        new_cols.append(col)

df_new = df_new.select(new_cols)

df_new.write_parquet(f, compression="zstd")

df_final = pl.read_parquet(f)
final_null_count = df_final['symbol_index'].is_null().sum()
print(f"  ✅ 修复完成！null count：{final_null_count} / {len(df_final)}")

print("\n" + "="*80)

EOF