import sys
import os
sys.path.insert(0, '.')
import time
import gc
import polars as pl
import glob
from joblib import Parallel, delayed
from collections import defaultdict

print("="*80)
print("🚀 min60因子缓存重建 (完全流式处理：边算边写，不等全部！)")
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

# Step 1: 获取所有股票
print("\nStep 1: Getting all stock codes...")
all_files = sorted(glob.glob(f"{raw_path}/year=*/month=*/data.parquet"))
all_stocks_set = set()
for f in all_files:
    df = pl.read_parquet(f)
    all_stocks_set.update(df['stock_code'].unique().to_list())
all_stocks = sorted(all_stocks_set)
print(f"Total stocks: {len(all_stocks)}")

# 分批处理（每批500只股票）
BATCH_SIZE = 500
total_batches = (len(all_stocks) + BATCH_SIZE - 1) // BATCH_SIZE
print(f"Processing in {total_batches} batches (batch size: {BATCH_SIZE})")

# 先清空旧数据，避免混合
print(f"\n⚠️  清空旧数据以确保一致性...")
for f in glob.glob(factors_path + "/year=*/month=*/data.parquet"):
    os.remove(f)

total_records = 0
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
    
    # 关键！按月份立即写入！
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
    
    # 每个月份单独写入，追加或新建
    for (year, month), g in batch_factor_df.group_by(['year', 'month']):
        g = g.drop(['year', 'month'])
        
        out_dir = os.path.join(factors_path, f"year={year}", f"month={month:02d}")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "data.parquet")
        
        if os.path.exists(out_path):
            # 合并
            existing = pl.read_parquet(out_path)
            combined = pl.concat([existing, g], rechunk=True)
            combined = combined.sort(['symbol_index', time_col])
            combined.write_parquet(out_path, compression='zstd')
            print(f"  ✅ 追加 {year}-{month:02d}: +{len(g)} 条记录 (现共 {len(combined)})")
            total_records += len(g)
        else:
            # 新建
            g = g.sort(['symbol_index', time_col])
            g.write_parquet(out_path, compression='zstd')
            print(f"  ✅ 新建 {year}-{month:02d}: {len(g)} 条记录")
            total_records += len(g)
    
    # 清理内存
    del batch_factor_df
    gc.collect()
    
    batch_time = time.time() - t_batch
    elapsed_total = time.time() - t0
    print(f"  ✅ 本批完成! 耗时 {batch_time:.1f}s, 总记录数 {total_records:,}, 总耗时 {elapsed_total:.1f}s ({elapsed_total/60:.1f}min)")

# 最终总结
print("\n" + "="*80)
print("✅ 重建完成！（完全流式处理，边算边存，无需等全部！）")
total_time = time.time() - t0
print(f"Total time: {total_time:.1f}s ({total_time/60:.1f}min)")
print(f"Total stocks: {len(all_stocks)}")
print(f"Total records: {total_records:,}")

# 快速验证
print(f"\n快速验证:")
for y in [2022, 2023, 2024, 2025, 2026]:
    for m in [4]:
        path = f"{factors_path}/year={y}/month={m:02d}/data.parquet"
        if os.path.exists(path):
            df = pl.read_parquet(path)
            print(f"{y}-{m:02d}: {len(df):,}条, {df['symbol_index'].n_unique()}只股票")

print("="*80)
EOF