import sys
import os
sys.path.insert(0, os.getcwd())
import time
import gc
import polars as pl
import glob
from joblib import Parallel, delayed
from collections import defaultdict

print("="*80)
print("🚀 min60因子缓存重建 (股票并行计算 + 月份并行写入)")
print("="*80)

t0 = time.time()

from engines.symbol_map_manager import SymbolMapManager
from utils.config import load_config
config = load_config()
symbol_manager = SymbolMapManager(config)
raw_path = os.path.join(config['storage']['raw_path'], 'min60')
factors_path = os.path.join(config['storage']['factors_path'], 'min60')

os.makedirs(factors_path, exist_ok=True)

from engines.factors_46 import compute_factors_for_group

# Step 1: 获取所有股票和所有月份
print("\nStep 1: Getting all stock codes and months...")
all_files = sorted(glob.glob(f"{raw_path}/year=*/month=*/data.parquet"))
all_stocks_set = set()
for f in all_files:
    df = pl.read_parquet(f)
    all_stocks_set.update(df['stock_code'].unique().to_list())
all_stocks = sorted(all_stocks_set)
print(f"Total stocks: {len(all_stocks)}")

# 分批次处理股票（避免一次性读所有数据内存爆）
BATCH_SIZE = 500  # 每批500只股票
total_batches = (len(all_stocks) + BATCH_SIZE - 1) // BATCH_SIZE
print(f"Processing in {total_batches} batches (batch size: {BATCH_SIZE})")

# 最终的月份分桶
final_month_buckets = defaultdict(list)

for batch_idx in range(total_batches):
    print(f"\n=== Batch {batch_idx+1}/{total_batches} ===")
    t_batch = time.time()
    
    start_idx = batch_idx * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, len(all_stocks))
    batch_stocks = all_stocks[start_idx:end_idx]
    print(f"Stocks {start_idx}-{end_idx}: {len(batch_stocks)} stocks")
    
    # 读取这批股票的所有数据
    batch_raw = []
    file_count = 0
    for f in all_files:
        df = pl.read_parquet(f)
        df_filtered = df.filter(pl.col('stock_code').is_in(batch_stocks))
        if len(df_filtered) > 0:
            batch_raw.append(df_filtered)
        file_count += 1
    
    if len(batch_raw) == 0:
        print("  No data for this batch")
        continue
    
    # 合并
    batch_raw_df = pl.concat(batch_raw, rechunk=True)
    del batch_raw
    gc.collect()
    
    # 添加symbol_index
    stock_codes = batch_raw_df['stock_code'].to_list()
    symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
    batch_raw_df = batch_raw_df.with_columns(pl.Series("symbol_index", symbol_indices).cast(pl.Int32))
    
    print(f"  Loaded {len(batch_raw_df)} records from {file_count} files")
    
    # 按股票分组并行计算因子
    groups = list(batch_raw_df.group_by('symbol_index'))
    
    def process_stock_group(item):
        _, group = item
        try:
            result = compute_factors_for_group(group)
            return result
        except Exception as e:
            print(f"  Error: {e}")
            return None
    
    # 4进程并行计算
    results = Parallel(n_jobs=4, verbose=0)(delayed(process_stock_group)(g) for g in groups)
    batch_factor_dfs = [r for r in results if r is not None]
    
    # 合并这批的因子结果
    if len(batch_factor_dfs) == 0:
        print("  No factors computed")
        del batch_raw_df
        gc.collect()
        continue
    
    batch_factor_df = pl.concat(batch_factor_dfs, rechunk=True)
    
    # 清理内存
    del batch_raw_df
    del batch_factor_dfs
    gc.collect()
    
    # 按年月分桶，加入最终分桶
    if 'datetime' in batch_factor_df.columns:
        time_col = 'datetime'
    else:
        time_col = 'date'
    
    dates = batch_factor_df[time_col].to_list()
    years = [d.year if hasattr(d, 'year') else d.year() for d in dates]
    months = [d.month if hasattr(d, 'month') else d.month() for d in dates]
    batch_factor_df = batch_factor_df.with_columns([
        pl.Series("year", years),
        pl.Series("month", months)
    ])
    
    for (year, month), g in batch_factor_df.group_by(['year', 'month']):
        g = g.drop(['year', 'month'])
        final_month_buckets[(year, month)].append(g)
    
    # 清理内存
    del batch_factor_df
    gc.collect()
    
    batch_time = time.time() - t_batch
    print(f"  Batch done in {batch_time:.1f}s")

print("\n" + "="*80)
print("All batches completed!")
print(f"Final buckets: {len(final_month_buckets)} months")

# 合并每个月的所有批次
print("\nMerging monthly buckets...")
final_buckets = {}
for key, dfs in final_month_buckets.items():
    final_buckets[key] = pl.concat(dfs, rechunk=True)

del final_month_buckets
gc.collect()

# Step 5: 按月份并行写入（安全无冲突）
print("\nStep 5: Writing months in parallel...")
t_write = time.time()

def write_month(key, df):
    year, month = key
    out_dir = os.path.join(factors_path, f"year={year}", f"month={month:02d}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "data.parquet")
    
    # 排序并写入
    if 'datetime' in df.columns:
        time_col = 'datetime'
    else:
        time_col = 'date'
    df = df.sort(['symbol_index', time_col])
    df.write_parquet(out_path, compression='zstd')
    print(f"  Wrote {year}-{month:02d}: {len(df)} records")
    return len(df)

# 4进程并行写入，每个进程写一个月
write_results = Parallel(n_jobs=4, verbose=5)(
    delayed(write_month)(k, v) for k, v in final_buckets.items()
)

t_write_done = time.time()
total_records = sum(write_results)
print(f"Write done in {t_write_done - t_write:.1f}s")
print(f"Total records written: {total_records}")

# 最终总结
print("\n" + "="*80)
print("✅ 重建完成！")
total_time = time.time() - t0
print(f"Total time: {total_time:.1f}s ({total_time/60:.1f}min)")
print(f"Total stocks: {len(all_stocks)}")
print(f"Total months: {len(final_buckets)}")
print(f"Total records: {total_records}")
print("="*80)
