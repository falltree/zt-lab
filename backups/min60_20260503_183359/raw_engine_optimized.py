"""
极优化版raw_engine - 分批处理+立即保存
"""
import sys
import os
import glob
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from multiprocessing import Pool

def process_single_stock(file_path):
    """处理单支股票"""
    try:
        filename = os.path.basename(file_path)
        
        if '#' in filename:
            stock_code = filename.split('#')[1].replace('.txt', '')[:6]
        else:
            stock_code = filename.replace('.txt', '')[:6]
        
        df = pd.read_csv(file_path, encoding='gbk', header=None, skiprows=2, sep='\t',
                        names=['date', 'time', 'open', 'high', 'low', 'close', 'volume', 'amount'])
        
        if len(df) < 10:
            return None
        
        df = df[df['time'].notna()]
        if df.empty:
            return None
        
        df['time'] = df['time'].astype(int)
        df['time_str'] = df['time'].astype(str).str.zfill(4)
        df['datetime_str'] = df['date'] + ' ' + df['time_str']
        df['datetime'] = pd.to_datetime(df['datetime_str'], format='%Y/%m/%d %H%M')
        df = df.set_index('datetime')
        
        dt_idx = df.index.values
        opens = df['open'].values
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        volumes = df['volume'].values
        amounts = df['amount'].values
        
        hours = (dt_idx.astype('datetime64[h]').astype(int) % 24).astype(int)
        minutes = (dt_idx.astype('datetime64[m]').astype(int) % 60).astype(int)
        
        session = np.zeros(len(df), dtype=int)
        session[(hours == 9) & (minutes >= 35)] = 1
        session[(hours == 10) & (minutes <= 30)] = 1
        session[(hours == 10) & (minutes >= 35)] = 2
        session[(hours == 11) & (minutes <= 30)] = 2
        session[(hours == 13) & (minutes >= 5)] = 3
        session[(hours == 14) & (minutes <= 0)] = 3
        session[(hours == 14) & (minutes >= 5)] = 4
        session[(hours == 15) & (minutes == 0)] = 4
        
        valid = session > 0
        if not valid.any():
            return None
        
        dates = (dt_idx.astype('datetime64[D]').astype(int))
        group_keys = dates[valid] * 10 + session[valid]
        sort_idx = np.argsort(group_keys)
        
        group_keys_sorted = group_keys[sort_idx]
        dt_sorted = dt_idx[valid][sort_idx]
        opens_sorted = opens[valid][sort_idx]
        highs_sorted = highs[valid][sort_idx]
        lows_sorted = lows[valid][sort_idx]
        closes_sorted = closes[valid][sort_idx]
        volumes_sorted = volumes[valid][sort_idx]
        amounts_sorted = amounts[valid][sort_idx]
        
        unique_keys, unique_idx, counts = np.unique(group_keys_sorted, return_index=True, return_counts=True)
        
        result_list = []
        for key, idx in zip(unique_keys, unique_idx):
            n = counts[np.where(unique_keys == key)[0][0]]
            end_idx = idx + n - 1
            
            result_list.append({
                'datetime': pd.Timestamp(dt_sorted[end_idx]),
                'date': pd.Timestamp(dt_sorted[end_idx].astype('datetime64[D]')),
                'open': opens_sorted[idx],
                'high': np.max(highs_sorted[idx:end_idx+1]),
                'low': np.min(lows_sorted[idx:end_idx+1]),
                'close': closes_sorted[end_idx],
                'volume': np.sum(volumes_sorted[idx:end_idx+1]),
                'amount': np.sum(amounts_sorted[idx:end_idx+1]),
                'stock_code': stock_code
            })
        
        return pd.DataFrame(result_list)
    except:
        return None


def rebuild_min60_batch():
    """分批处理+立即保存"""
    from utils.config import load_config
    
    config = load_config()
    
    tdx_path = config['data_source']['tdx_path']
    raw_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), config['storage']['raw_path'])
    num_processes = config.get('engines', {}).get('num_processes', 6)
    compression = config['storage'].get('compression', 'snappy')
    
    min5_path = os.path.join(tdx_path, '5min')
    tdx_files = glob.glob(os.path.join(min5_path, '*.txt'))
    print(f"找到 {len(tdx_files)} 个文件")
    
    if not tdx_files:
        return False
    
    # 分批：每批200个文件
    batch_size = 200
    batches = [tdx_files[i:i+batch_size] for i in range(0, len(tdx_files), batch_size)]
    
    print(f"使用 {num_processes} 个进程，分 {len(batches)} 批处理...")
    
    start_time = time.time()
    total_success = 0
    
    for batch_idx, batch_files in enumerate(batches):
        batch_start = time.time()
        
        # 并行处理当前批次
        with Pool(processes=num_processes) as pool:
            results = pool.map(process_single_stock, batch_files, chunksize=20)
        
        # 收集成功的
        batch_dfs = [r for r in results if r is not None and not r.empty]
        total_success += len(batch_dfs)
        
        if batch_dfs:
            # 合并
            combined = pd.concat(batch_dfs, ignore_index=True)
            combined['year'] = combined['date'].dt.year
            combined['month'] = combined['date'].dt.month
            
            # 按年月保存
            for (year_val, month_val), group in combined.groupby(['year', 'month']):
                output_dir = os.path.join(raw_path, 'min60', f'year={year_val}', f'month={month_val:02d}')
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(output_dir, 'data.parquet')
                
                save_df = group.drop(['year', 'month'], axis=1)
                
                try:
                    if os.path.exists(output_path):
                        old_df = pd.read_parquet(output_path)
                        save_df = pd.concat([old_df, save_df], ignore_index=True)
                        save_df = save_df.drop_duplicates(subset=['datetime', 'stock_code'], keep='last')
                except Exception as e:
                    print(f"    警告: 读取旧文件失败，将覆盖: {e}")
                
                save_df.to_parquet(output_path, compression=compression)
        
        batch_time = time.time() - batch_start
        total_time = time.time() - start_time
        progress = (batch_idx + 1) / len(batches) * 100
        
        print(f"批次 {batch_idx+1}/{len(batches)} ({progress:.1f}%), "
              f"成功 {len(batch_dfs)}/{len(batch_files)}, "
              f"累计 {total_success}, "
              f"本批 {batch_time:.1f}秒, 总计 {total_time:.1f}秒", flush=True)
    
    total_time = time.time() - start_time
    print("=" * 80)
    print(f"✅ 数据重建完成！总耗时: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
    print(f"成功处理 {total_success} 支股票")
    print("=" * 80)
    return True


if __name__ == '__main__':
    print("=" * 80)
    print("开始极快速重建 min60 数据（分批处理版）")
    print("=" * 80)
    
    rebuild_min60_batch()
