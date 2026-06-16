import sys
import os
sys.path.insert(0, os.getcwd())
import time
import gc
import polars as pl

print("="*80)
print("🚀 min60因子缓存重建 (分批计算 + 实时保存)")
print("="*80)

t0 = time.time()

# Step 1: 加载数据
print("\nStep 1: Loading all raw data...")
from engines.symbol_map_manager import SymbolMapManager
from utils.config import load_config
config = load_config()
symbol_manager = SymbolMapManager(config)
raw_path = os.path.join(config['storage']['raw_path'], 'min60')

dfs = []
file_count = 0
import glob
for f in sorted(glob.glob(f"{raw_path}/year=*/month=*/data.parquet")):
    df = pl.read_parquet(f)
    dfs.append(df)
    file_count += 1
    if file_count % 10 == 0:
        print(f"  Loaded {file_count} files...")

print(f"Loaded {file_count} files, total records: {sum(len(d) for d in dfs)}")
df_full = pl.concat(dfs, rechunk=True)
del dfs
gc.collect()

# Step 2: 转换stock_code到symbol_index
print("\nStep 2: Converting stock_code to symbol_index...")
stock_codes = df_full['stock_code'].to_list()
symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
df_full = df_full.with_columns(pl.Series("symbol_index", symbol_indices).cast(pl.Int32))
df_full = df_full.sort(['symbol_index', 'date'])
print(f"Data ready: {len(df_full)} records")

# Step 3: 定义保存函数
print("\nStep 3: Setting up save function...")
factors_path = os.path.join(config['storage']['factors_path'], 'min60')
os.makedirs(factors_path, exist_ok=True)

def save_batch(batch_df, year, month):
    out_dir = os.path.join(factors_path, f"year={year}", f"month={month:02d}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "data.parquet")
    
    # 如果文件已存在，追加合并
    if os.path.exists(out_path):
        existing = pl.read_parquet(out_path)
        combined = pl.concat([existing, batch_df], rechunk=True)
        combined = combined.sort(['symbol_index', 'date'])
        combined.write_parquet(out_path, compression='zstd')
        print(f"    Merged into existing {year}-{month:02d}: {len(batch_df)} new records")
    else:
        batch_df.write_parquet(out_path, compression='zstd')
        print(f"    Saved {year}-{month:02d}: {len(batch_df)} records")

# Step 4: 分批计算并保存
print("\nStep 4: Computing factors in batches...")
from engines.factors_46 import compute_factors_batch_and_save

compute_factors_batch_and_save(
    df_full, 
    data_type='min60', 
    batch_size=300,  # 每批300只股票
    n_jobs=2,        # 2个worker
    save_func=save_batch
)

t1 = time.time()
total_time = t1 - t0

print("\n" + "="*80)
print("📊 重建完成！")
print("="*80)
print(f"总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
print(f"成功: True")
print("="*80)
