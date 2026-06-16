
import sys
import os
sys.path.insert(0, '.')
import polars as pl
import glob
from utils.config import load_config
from engines.symbol_map_manager import SymbolMapManager

print("="*80)
print("✅ 修复所有剩余 nulls")
print("="*80)
print()

config = load_config()
symbol_manager = SymbolMapManager(config)
factors_path = "storage/factors/min60"
all_files = sorted(glob.glob(f"{factors_path}/year=*/month=*/data.parquet"))

success_count = 0

for f in all_files:
    try:
        df = pl.read_parquet(f)
        null_count = df['symbol_index'].is_null().sum()
        
        if null_count == 0:
            success_count += 1
            continue
            
        print(f"\n{f}")
        print(f"  current nulls: {null_count}")
        
        # 修复！
        stock_codes = df['stock_code'].to_list()
        symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
        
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
        df_new.write_parquet(f, compression='zstd')
        
        # 验证！
        df_final = pl.read_parquet(f)
        final_null_count = df_final['symbol_index'].is_null().sum()
        print(f"  ✅ done, final nulls {final_null_count}")
        
        success_count +=1
        
    except Exception as e:
        print(f"  ❌ error {e}")

print()
print("="*80)
print(f"✅ done, success {success_count} of {len(all_files)}")

EOF