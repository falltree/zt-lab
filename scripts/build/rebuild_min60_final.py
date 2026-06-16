
"""
重建min60的因子和横截面
先用股票分批方式重建因子，再用CSEngine重建CS
"""
import sys
import os
sys.path.insert(0, os.getcwd())
import time
import gc
import polars as pl
import glob

from engines.symbol_map_manager import SymbolMapManager
from engines.factors_46 import compute_factors_for_group
from engines.cs_engine import CSEngine
from utils.config import load_config

config = load_config()
symbol_manager = SymbolMapManager(config)
cs_engine = CSEngine(config)

raw_path = os.path.join(config['storage']['raw_path'], 'min60')
factors_path = os.path.join(config['storage']['factors_path'], 'min60')

os.makedirs(factors_path, exist_ok=True)

def get_all_months(freq='daily'):
    from pathlib import Path
    RAW_PATH = Path(config['storage']['raw_path'])
    freq_path = RAW_PATH / freq
    months = []
    for year_dir in sorted(freq_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            parquet_file = month_dir / 'data.parquet'
            if parquet_file.exists():
                year = int(year_dir.name.replace("year=", ""))
                month = int(month_dir.name.replace("month=", ""))
                months.append((year, month))
    return sorted(months)

def save_batch(batch_df, year, month):
    out_dir = os.path.join(factors_path, f"year={year}", f"month={month:02d}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "data.parquet")
    
    if os.path.exists(out_path):
        existing = pl.read_parquet(out_path)
        combined = pl.concat([existing, batch_df], rechunk=True)
        combined = combined.sort(['symbol_index', 'date'])
        combined.write_parquet(out_path, compression='zstd')
    else:
        batch_df.write_parquet(out_path, compression='zstd')

def main():
    print("="*80)
    print("  Step 1: 重建min60因子（股票分批处理）")
    print("="*80)
    t0 = time.time()
    
    print("\nGetting all stock codes...")
    all_files = sorted(glob.glob(f"{raw_path}/year=*/month=*/data.parquet"))
    first_file = all_files[0]
    sample_df = pl.read_parquet(first_file)
    all_stocks = sorted(sample_df['stock_code'].unique().to_list())
    print(f"Total stocks: {len(all_stocks)}")
    
    batch_size = 100
    total_batches = (len(all_stocks) + batch_size - 1) // batch_size
    print(f"Total batches: {total_batches} (batch_size={batch_size})")
    
    total_time = 0
    total_records = 0
    file_count = 0
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(all_stocks))
        batch_stocks = all_stocks[start_idx:end_idx]
        
        t_batch = time.time()
        print(f"\nBatch {batch_idx+1}/{total_batches}: Stocks {start_idx}-{end_idx} ({len(batch_stocks)} stocks)")
        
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
        
        stock_codes = batch_raw['stock_code'].to_list()
        symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
        batch_raw = batch_raw.with_columns(pl.Series("symbol_index", symbol_indices).cast(pl.Int32))
        batch_raw = batch_raw.sort(['symbol_index', 'date'])
        
        print(f"  Loaded {len(batch_raw)} records from {file_count} files")
        
        res_batch_dfs = []
        groups = list(batch_raw.group_by('symbol_index'))
        for _, group in groups:
            try:
                result = compute_factors_for_group(group)
                res_batch_dfs.append(result)
            except Exception as e:
                print(f"  Error: {e}")
        
        batch_df = pl.concat(res_batch_dfs, rechunk=True)
        del res_batch_dfs
        del batch_raw
        gc.collect()
        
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
        total_records += len(batch_df)
        
        print(f"  Batch {batch_idx+1} done in {batch_time:.1f}s")
        
        del batch_df
        gc.collect()
        
        if (batch_idx + 1) % 5 == 0:
            t_now = time.time()
            elapsed = t_now - t0
            avg_time = total_time / (batch_idx + 1)
            remaining = avg_time * (total_batches - batch_idx - 1)
            print(f"\n  Progress: {batch_idx+1}/{total_batches} batches")
            print(f"  Total records: {total_records:,}")
            print(f"  Elapsed: {elapsed:.1f}s, Avg: {avg_time:.1f}s/batch")
            print(f"  Estimated remaining: {remaining:.1f}s ({remaining/60:.1f} min)")
    
    t1 = time.time()
    total_time_1 = t1 - t0
    
    print("\n" + "="*80)
    print("  Step 1 完成！")
    print("="*80)
    print(f"总耗时: {total_time_1:.2f} 秒 ({total_time_1/60:.2f} 分钟)")
    print(f"总记录: {total_records:,}")
    
    print("\n" + "="*80)
    print("  Step 2: 重建min60横截面数据")
    print("="*80)
    
    t2 = time.time()
    success = cs_engine.rebuild_cs_efficient('min60', confirm=True)
    t3 = time.time()
    total_time_2 = t3 - t2
    
    print("\n" + "="*80)
    if success:
        print("  Step 2 完成！")
    else:
        print("  Step 2 失败！")
    print("="*80)
    print(f"总耗时: {total_time_2:.2f} 秒 ({total_time_2/60:.2f} 分钟)")
    
    total_all_time = t3 - t0
    print("\n" + "="*80)
    print("  全部完成！")
    print("="*80)
    print(f"总耗时: {total_all_time:.2f} 秒 ({total_all_time/60:.2f} 分钟)")
    print("="*80)


if __name__ == '__main__':
    main()

