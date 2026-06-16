
"""
工业级因子 + 横截面缓存重建方案

核心设计：
1. 流式分块：每月单独处理，不会爆内存
2. 向量化计算：使用项目中正确的compute_all_factors_parallel（并行向量计算）
3. 严格内存控制：降精度+立即释放
4. 保守并行：只用2-3个worker

执行流程：
for each month:
    load raw (1 month)
    compute factors (using compute_all_factors_parallel)
    compute CS (cross-section)
    write factor + cs
    del + gc
"""

import sys
import os
sys.path.insert(0, os.getcwd())
import time
import gc
import polars as pl
import numpy as np
from pathlib import Path

from engines.symbol_map_manager import SymbolMapManager
from engines.factors_46 import compute_all_factors_parallel
from utils.config import load_config

config = load_config()
symbol_manager = SymbolMapManager(config)

RAW_PATH = Path(config['storage']['raw_path'])
FACTORS_PATH = Path(config['storage']['factors_path'])
CS_PATH = Path(config['storage']['cs_path'])


def get_all_months(freq='daily'):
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


def compute_cs(df):
    result = df.clone()
    factor_cols = [c for c in df.columns 
                   if c not in ['datetime', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'stock_code', 'symbol_index', '__index_level_0__']
                   and not c.endswith('_rank') and not c.endswith('_std')]
    
    for col in factor_cols:
        if col not in result.columns:
            continue
        result = result.with_columns(
            pl.col(col)
            .rank(method='min')
            .over('date')
            .alias(f'{col}_rank_raw')
        )
        result = result.with_columns(
            pl.col(col)
            .count()
            .over('date')
            .alias(f'{col}_count')
        )
        result = result.with_columns(
            ((pl.col(f'{col}_rank_raw') - 1) / (pl.col(f'{col}_count') - 1 + 1e-10)) * 2 - 1
            .alias(f'{col}_rank')
        )
        result = result.drop([f'{col}_rank_raw', f'{col}_count'])
    
    return result


def process_month_batch(year, month, freq='daily'):
    print(f"\n  Processing {year}-{month:02d}...")
    
    # 检查是否已经处理过
    factor_file = FACTORS_PATH / freq / f"year={year}" / f"month={month:02d}" / 'data.parquet'
    cs_file = CS_PATH / freq / f"year={year}" / f"month={month:02d}" / 'data.parquet'
    if factor_file.exists() and cs_file.exists():
        print(f"    Already processed, skipping...")
        df = pl.read_parquet(factor_file)
        return len(df)
    
    raw_file = RAW_PATH / freq / f"year={year}" / f"month={month:02d}" / 'data.parquet'
    if not raw_file.exists():
        print(f"    File not found: {raw_file}")
        return 0
    
    df = pl.read_parquet(raw_file)
    print(f"    Loaded {len(df)} records")
    
    for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        if col in df.columns:
            df = df.with_columns(df[col].cast(pl.Float32))
    
    if freq == 'min60' and 'stock_code' in df.columns:
        stock_codes = df['stock_code'].to_list()
        symbol_indices = [symbol_manager.get_index(code) for code in stock_codes]
        df = df.with_columns(pl.Series("symbol_index", symbol_indices).cast(pl.Int32))
    
    print(f"    Computing factors...")
    df = compute_all_factors_parallel(df, data_type=freq, n_jobs=2)
    
    factor_file = FACTORS_PATH / freq / f"year={year}" / f"month={month:02d}" / 'data.parquet'
    factor_file.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(factor_file, compression='zstd')
    print(f"    Saved factors: {factor_file}")
    
    factor_records = len(df)
    
    print(f"    Computing CS...")
    df_cs = compute_cs(df)
    
    cs_file = CS_PATH / freq / f"year={year}" / f"month={month:02d}" / 'data.parquet'
    cs_file.parent.mkdir(parents=True, exist_ok=True)
    df_cs.write_parquet(cs_file, compression='zstd')
    print(f"    Saved CS: {cs_file}")
    
    del df, df_cs
    gc.collect()
    
    return factor_records


def main():
    freq = 'min60'
    print("="*80)
    print(f"  工业级 {freq} Factor + CS 重建")
    print("="*80)
    
    t0 = time.time()
    
    months = get_all_months(freq)
    print(f"\nFound {len(months)} months to process")
    
    total_records = 0
    
    for idx, (year, month) in enumerate(months):
        t_month = time.time()
        
        records = process_month_batch(year, month, freq)
        total_records += records
        
        t_month = time.time() - t_month
        
        if (idx + 1) % 10 == 0 or idx == 0:
            elapsed = time.time() - t0
            avg_time = elapsed / (idx + 1)
            remaining = avg_time * (len(months) - idx - 1)
            print(f"\n  Progress: {idx+1}/{len(months)} months")
            print(f"  Total records: {total_records:,}")
            print(f"  Elapsed: {elapsed:.1f}s, Avg: {avg_time:.1f}s/month")
            print(f"  Estimated remaining: {remaining:.1f}s ({remaining/60:.1f} min)")
    
    t1 = time.time()
    total_time = t1 - t0
    
    print("\n" + "="*80)
    print("  重建完成！")
    print("="*80)
    print(f"总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    print(f"总记录: {total_records:,}")
    print(f"月份数: {len(months)}")
    print("="*80)


if __name__ == '__main__':
    main()

