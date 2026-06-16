#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证raw数据和通达信原始txt文件一致性
"""
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config
from engines.raw_engine import RawEngine

config = load_config()

def parse_tdx_txt(file_path):
    """直接解析通达信原始txt文件（不通过raw_engine的parse_txt_file）"""
    with open(file_path, 'r', encoding='gbk') as f:
        lines = f.readlines()
    
    if len(lines) < 3:
        return None
    
    data = []
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        
        fields = line.split()
        if len(fields) < 7:
            continue
        
        date_str = fields[0]
        try:
            date = pd.to_datetime(date_str)
        except:
            continue
        
        open_val = float(fields[1])
        high_val = float(fields[2])
        low_val = float(fields[3])
        close_val = float(fields[4])
        vol_val = int(fields[5]) * 100
        amount_val = float(fields[6])
        
        data.append({
            'date': date,
            'open': open_val,
            'high': high_val,
            'low': low_val,
            'close': close_val,
            'volume': vol_val,
            'amount': amount_val
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values('date').reset_index(drop=True)
    return df

def compare_single_stock(file_name, show_sample=True):
    print("=" * 100)
    print(f"验证股票: {file_name}")
    print("=" * 100)
    print()
    
    # 1. 从原始txt解析
    file_path = Path(config['data_source']['tdx_path']) / file_name
    if not file_path.exists():
        print(f"❌ 原始文件不存在: {file_path}")
        print()
        return False
    
    print("1. 解析原始txt文件...")
    original_df = parse_tdx_txt(file_path)
    if original_df is None or len(original_df) == 0:
        print(f"❌ 原始文件解析失败或为空")
        print()
        return False
    print(f"✅ 原始数据: {len(original_df)} 条记录")
    print(f"日期范围: {original_df['date'].min().date()} - {original_df['date'].max().date()}")
    print()
    
    # 2. 从parquet加载转换后的数据
    print("2. 从storage/raw加载转换后数据...")
    raw_engine = RawEngine(config)
    raw_data = raw_engine.load_all_stocks(restore_symbols=True)
    
    # 提取股票代码
    exchange, stock_code = raw_engine._parse_stock_code_from_filename(file_name)
    if stock_code not in raw_data:
        print(f"❌ 转换后数据中没有找到股票: {stock_code}")
        print()
        return False
    
    converted_df = raw_data[stock_code].sort_values('date').reset_index(drop=True)
    print(f"✅ 转换后数据: {len(converted_df)} 条记录")
    print(f"日期范围: {converted_df['date'].min().date()} - {converted_df['date'].max().date()}")
    print()
    
    # 3. 对比记录数
    print("3. 对比记录数...")
    if len(original_df) != len(converted_df):
        print(f"❌ 记录数不一致! 原始: {len(original_df)}, 转换后: {len(converted_df)}")
        print()
        return False
    print(f"✅ 记录数一致")
    print()
    
    # 4. 合并对比
    print("4. 合并并逐字段对比...")
    merged_df = pd.merge(
        original_df, 
        converted_df[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']], 
        on='date', 
        suffixes=('_original', '_converted'), 
        how='inner'
    )
    
    if len(merged_df) != len(original_df):
        print(f"❌ 合并后的记录数不一致!")
        print()
        return False
    
    # 对比每个字段
    fields_to_check = ['open', 'high', 'low', 'close', 'volume', 'amount']
    all_ok = True
    
    for field in fields_to_check:
        orig_col = f'{field}_original'
        conv_col = f'{field}_converted'
        
        if field in ['volume']:
            # 整数用绝对等于
            diff = (merged_df[orig_col] != merged_df[conv_col]).sum()
        else:
            # 浮点数用0.0001精度
            diff = (abs(merged_df[orig_col] - merged_df[conv_col]) > 0.0001).sum()
        
        if diff > 0:
            print(f"❌ 字段 {field:10} 有 {diff} 条不一致!")
            all_ok = False
        else:
            print(f"✅ 字段 {field:10} 完全一致!")
    
    print()
    
    # 5. 如果有不一致，显示样例
    if not all_ok and show_sample:
        print("不一致的样例 (前5条):")
        print("-" * 100)
        sample_diff = merged_df.copy()
        for field in fields_to_check:
            orig_col = f'{field}_original'
            conv_col = f'{field}_converted'
            if field in ['volume']:
                sample_diff[f'{field}_diff'] = sample_diff[orig_col] != sample_diff[conv_col]
            else:
                sample_diff[f'{field}_diff'] = abs(sample_diff[orig_col] - sample_diff[conv_col]) > 0.0001
        
        any_diff = sample_diff[[f'{field}_diff' for field in fields_to_check]].any(axis=1)
        diff_sample = sample_diff[any_diff].head(5)
        
        display_cols = ['date']
        for field in fields_to_check:
            display_cols.append(f'{field}_original')
            display_cols.append(f'{field}_converted')
        
        print(diff_sample[display_cols].to_string(index=False))
        print()
    elif all_ok:
        print("✅ 所有字段完全一致!")
        print()
    
    print("=" * 100)
    return all_ok

def main():
    print()
    print("=" * 100)
    print("验证通达信原始数据和转换后raw数据一致性")
    print("=" * 100)
    print()
    
    # 先列出所有txt文件
    tdx_dir = Path(config['data_source']['tdx_path'])
    all_txt_files = sorted([f.name for f in tdx_dir.glob('*.txt') if not f.name.startswith('BJ#')])
    
    print(f"找到 {len(all_txt_files)} 个非北交所txt文件")
    print()
    
    # 随机选5个（不同市场）
    import random
    random.seed(42)
    sample_files = random.sample(all_txt_files, min(10, len(all_txt_files)))
    
    # 确保覆盖不同市场
    if any('SH#' in f for f in all_txt_files):
        sample_files.append([f for f in all_txt_files if 'SH#' in f][0])
    if any('SZ#' in f for f in all_txt_files):
        sample_files.append([f for f in all_txt_files if 'SZ#' in f and '300' not in f and '000' in f][0])
    if any('SZ#3' in f for f in all_txt_files):
        sample_files.append([f for f in all_txt_files if 'SZ#3' in f][0])
    
    # 去重
    sample_files = list(set(sample_files))
    
    print(f"将抽样验证: {len(sample_files)} 个文件")
    print()
    
    results = {}
    for file in sample_files:
        try:
            results[file] = compare_single_stock(file, show_sample=True)
        except Exception as e:
            print(f"❌ 验证 {file} 发生错误: {e}")
            results[file] = False
        print()
    
    print()
    print("=" * 100)
    print("总结")
    print("=" * 100)
    total_ok = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"验证文件数: {total}")
    print(f"完全一致: {total_ok}")
    print(f"不一致: {total - total_ok}")
    print()
    for file, ok in results.items():
        status = "✅ 一致" if ok else "❌ 不一致"
        print(f"{status} {file}")
    
    return 0 if total_ok == total else 1

if __name__ == "__main__":
    sys.exit(main())
