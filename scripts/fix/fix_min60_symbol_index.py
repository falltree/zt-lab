
import sys
import os
sys.path.insert(0, '.')
import polars as pl
import glob
from utils.config import load_config
from engines.symbol_map_manager import SymbolMapManager

print("="*80)
print("✅ 修复 min60 因子数据的 symbol_index（完全修复版）")
print("="*80)

config = load_config()
symbol_manager = SymbolMapManager(config)

# 第1步：先从 raw/min60 中收集所有股票代码，确保都注册了
print("\n=== 第1步：收集并注册所有 raw/min60 的股票代码 ===")
raw_path = "storage/raw/min60"
all_raw_files = sorted(glob.glob(f"{raw_path}/year=*/month=*/data.parquet"))
all_stock_codes = set()
for f in all_raw_files:
    df = pl.read_parquet(f)
    all_stock_codes.update(df['stock_code'].to_list())

# 注册所有股票
all_stock_codes = sorted(all_stock_codes)
symbol_manager.register_symbols(all_stock_codes)

print(f"注册了 {len(all_stock_codes)} 个股票代码！")
print(f"当前 symbol map 总股票数：{len(symbol_manager.symbol_to_index)}")

# 第2步：修复所有 factors/min60 文件
print("\n=== 第2步：修复所有 factors/min60 文件 ===")
factors_path = "storage/factors/min60"
all_files = sorted(glob.glob(f"{factors_path}/year=*/month=*/data.parquet"))

print(f"\n发现 {len(all_files)} 个月的数据文件")

success_count = 0
error_count = 0

for f in all_files:
    try:
        print(f"\n处理: {f}")
        
        df = pl.read_parquet(f)
        
        # 检查是否需要修复
        if 'symbol_index' not in df.columns:
            print(f"  跳过，无symbol_index列")
            continue
            
        null_count = df['symbol_index'].is_null().sum()
        print(f"  当前 null count：{null_count} / {len(df)}")
        
        if null_count == 0:
            print(f"  无需修复")
            success_count += 1
            continue
            
        # 从stock_code修复symbol_index
        print(f"  正在修复...")
        stock_codes = df['stock_code'].to_list()
        symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
        
        # 检查新的null count
        new_nulls = sum(1 for x in symbol_indices if x is None)
        print(f"  生成后的 null count：{new_nulls}")
        
        # 替换列
        df_new = df.drop('symbol_index')
        df_new = df_new.with_columns(pl.Series('symbol_index', symbol_indices).cast(pl.Int32))
        
        # 保持原列顺序
        col_order = [c for c in df.columns]
        
        # 重建正确顺序
        new_cols = []
        for col in col_order:
            if col == 'symbol_index':
                new_cols.append('symbol_index')
            elif col in df_new.columns:
                new_cols.append(col)
        
        df_new = df_new.select(new_cols)
        
        # 保存
        df_new.write_parquet(f, compression="zstd")
        
        # 验证
        df_final = pl.read_parquet(f)
        final_null_count = df_final['symbol_index'].is_null().sum()
        print(f"  ✅ 修复完成！null count：{final_null_count} / {len(df_final)}")
        
        if final_null_count > 0:
            print(f"  ⚠️  还有 {final_null_count} 个 null")
        
        success_count += 1
        
    except Exception as e:
        print(f"  ❌ 错误：{e}")
        import traceback
        print(f"  Traceback：{traceback.format_exc()}")
        error_count += 1

print("\n" + "="*80)
print(f"✅ 修复完成！")
print(f"成功：{success_count}")
print(f"失败：{error_count}")
print("="*80)

