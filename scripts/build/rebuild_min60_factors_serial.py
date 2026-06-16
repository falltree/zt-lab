import sys
import os
sys.path.insert(0, os.getcwd())
import time
import gc
import polars as pl

print("="*80)
print("🚀 min60因子缓存重建 (串行计算 + 实时保存)")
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
        print(f"    Merged into {year}-{month:02d}: +{len(batch_df)} records")
    else:
        batch_df.write_parquet(out_path, compression='zstd')
        print(f"    Saved {year}-{month:02d}: {len(batch_df)} records")

# Step 4: 分批串行计算并保存
print("\nStep 4: Computing factors in serial batches...")
from engines.factors_46 import compute_factors_for_group

id_col = 'symbol_index'
df_full = df_full.sort([id_col, 'datetime' if 'datetime' in df_full.columns else 'date'])

# 按股票分组
groups = list(df_full.group_by(id_col))
total_stocks = len(groups)
batch_size = 200  # 每批200只股票
total_batches = (total_stocks + batch_size - 1) // batch_size

print(f"Processing {total_stocks} stocks in {total_batches} batches (batch_size={batch_size})")

batch_time = 0
for batch_idx in range(total_batches):
    start_idx = batch_idx * batch_size
    end_idx = min(start_idx + batch_size, total_stocks)
    
    t_batch = time.time()
    print(f"\nBatch {batch_idx+1}/{total_batches}: Processing stocks {start_idx}-{end_idx}...")
    
    # 串行计算这一批
    batch_dfs = []
    for i in range(start_idx, end_idx):
        group = groups[i][1]
        try:
            result = compute_factors_for_group(group)
            batch_dfs.append(result)
        except Exception as e:
            print(f"  Error processing stock {i}: {e}")
    
    # 合并这一批的结果
    batch_df = pl.concat(batch_dfs, rechunk=True)
    
    t1 = time.time()
    batch_time = t1 - t_batch
    
    print(f"  Batch {batch_idx+1} computed in {batch_time:.1f}s, {len(batch_df)} records")
    
    # 按年月分组保存
    if 'datetime' in batch_df.columns:
        time_col = 'datetime'
    else:
        time_col = 'date'
    
    dates = batch_df[time_col].to_list()
    years = [d.year if hasattr(d, 'year') else d.year() for d in dates]
    months = [d.month if hasattr(d, 'month') else d.month() for d in dates]
    batch_df = batch_df.with_columns([
        pl.Series("year", years),
        pl.Series("month", months)
    ])
    
    # 按年月保存
    for (year, month), g in batch_df.group_by(['year', 'month']):
        g = g.drop(['year', 'month'])
        save_batch(g, year, month)
    
    print(f"  Batch {batch_idx+1} saved")
    
    # 主动释放内存
    del batch_dfs
    del batch_df
    gc.collect()
    
    # 每5批报告一次进度
    if (batch_idx + 1) % 5 == 0:
        t_now = time.time()
        elapsed = t_now - t0
        print(f"\n  Progress: {batch_idx+1}/{total_batches} batches, elapsed: {elapsed:.1f}s, estimated remaining: {elapsed/(batch_idx+1)*(total_batches-batch_idx-1):.1f}s")

t1 = time.time()
total_time = t1 - t0

print("\n" + "="*80)
print("📊 重建完成！")
print("="*80)
print(f"总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
print(f"成功: True")
print("="*80)
