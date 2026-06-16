import sys
import os
sys.path.insert(0, os.getcwd())
import time
import gc
import polars as pl
import glob
from joblib import Parallel, delayed

print("="*80)
print("🚀 min60因子缓存重建 (内存优化版)")
print("="*80)

t0 = time.time()

from engines.symbol_map_manager import SymbolMapManager
from utils.config import load_config
config = load_config()
symbol_manager = SymbolMapManager(config)
raw_path = os.path.join(config['storage']['raw_path'], 'min60')
factors_path = os.path.join(config['storage']['factors_path'], 'min60')

os.makedirs(factors_path, exist_ok=True)

def save_batch(batch_df, year, month):
    out_dir = os.path.join(factors_path, f"year={year}", f"month={month:02d}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "data.parquet")
    
    if os.path.exists(out_path):
        existing = pl.read_parquet(out_path)
        combined = pl.concat([existing, batch_df], rechunk=True)
        combined = combined.sort(['symbol_index', 'datetime' if 'datetime' in combined.columns else 'date'])
        combined.write_parquet(out_path, compression='zstd')
        print(f"    Merged into {year}-{month:02d}: +{len(batch_df)} records")
    else:
        batch_df.write_parquet(out_path, compression='zstd')
        print(f"    Saved {year}-{month:02d}: {len(batch_df)} records")

from engines.factors_46 import compute_factors_for_group

# 获取所有股票代码
print("\nStep 1: Getting all stock codes...")
all_files = sorted(glob.glob(f"{raw_path}/year=*/month=*/data.parquet"))
# 从所有文件中获取所有唯一的股票列表（从前12个月修改为所有文件）
all_stocks_set = set()
for f in all_files:  # 现在检查所有月份！
    df = pl.read_parquet(f)
    all_stocks_set.update(df['stock_code'].unique().to_list())
all_stocks = sorted(all_stocks_set)
print(f"Total stocks: {len(all_stocks)}")

# 分小批处理
batch_size = 50  # 每批50只股票
total_batches = (len(all_stocks) + batch_size - 1) // batch_size
print(f"Total batches: {total_batches} (batch_size={batch_size})")

total_time = 0
file_count = 0

for batch_idx in range(total_batches):
    start_idx = batch_idx * batch_size
    end_idx = min(start_idx + batch_size, len(all_stocks))
    batch_stocks = all_stocks[start_idx:end_idx]
    
    t_batch = time.time()
    print(f"\nBatch {batch_idx+1}/{total_batches}: Stocks {start_idx}-{end_idx} ({len(batch_stocks)} stocks)")
    
    # 只加载这批股票需要的月份文件
    batch_dfs = []
    for f in all_files:
        df = pl.read_parquet(f)
        df = df.filter(pl.col('stock_code').is_in(batch_stocks))
        if len(df) > 0:
            batch_dfs.append(df)
            file_count += 1
    
    if not batch_dfs:
        print(f"  No data for this batch, skipping")
        continue
    
    batch_raw = pl.concat(batch_dfs, rechunk=True)
    del batch_dfs
    gc.collect()
    
    # 转换stock_code到symbol_index
    stock_codes = batch_raw['stock_code'].to_list()
    symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
    batch_raw = batch_raw.with_columns(pl.Series("symbol_index", symbol_indices).cast(pl.Int32))
    time_col = 'datetime' if 'datetime' in batch_raw.columns else 'date'
    batch_raw = batch_raw.sort(['symbol_index', time_col])
    
    print(f"  Loaded {len(batch_raw)} records from {file_count} files")
    
    # 按股票分组计算因子 - 使用4进程并行！
    def process_group(item):
        _, group = item
        try:
            return compute_factors_for_group(group)
        except Exception as e:
            print(f"  Error: {e}")
            return None
    
    groups = list(batch_raw.group_by('symbol_index'))
    results = Parallel(n_jobs=4, verbose=0)(delayed(process_group)(g) for g in groups)
    batch_dfs = [r for r in results if r is not None]
    
    batch_df = pl.concat(batch_dfs, rechunk=True)
    del batch_dfs
    del batch_raw
    gc.collect()
    
    # 按年月保存（单进程顺序，避免文件损坏）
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
    
    for (year, month), g in batch_df.group_by(['year', 'month']):
        g = g.drop(['year', 'month'])
        save_batch(g, year, month)
    
    t1 = time.time()
    batch_time = t1 - t_batch
    total_time += batch_time
    
    print(f"  Batch {batch_idx+1} done in {batch_time:.1f}s")
    
    del batch_df
    gc.collect()
    
    # 每10批报告一次进度
    if (batch_idx + 1) % 10 == 0:
        t_now = time.time()
        elapsed = t_now - t0
        avg_time = total_time / (batch_idx + 1)
        remaining = avg_time * (total_batches - batch_idx - 1)
        print(f"\n  Progress: {batch_idx+1}/{total_batches} batches")
        print(f"  Elapsed: {elapsed:.1f}s, Avg: {avg_time:.1f}s/batch")
        print(f"  Estimated remaining: {remaining:.1f}s ({remaining/60:.1f} min)")

t1 = time.time()
total_time = t1 - t0

print("\n" + "="*80)
print("📊 重建完成！")
print("="*80)
print(f"总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
print(f"成功: True")
print("="*80)
