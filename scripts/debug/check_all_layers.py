#!/usr/bin/env python3
"""
全面检查所有层数据
- Raw层
- Factor层
- CS层
"""
import sys
import os
from pathlib import Path
import polars as pl
import numpy as np
sys.path.insert(0, '/home/falltree/zt-lab')
from utils.config import load_config
from engines.symbol_map_manager import SymbolMapManager

config = load_config()
manager = SymbolMapManager(config)

print("="*80)
print("               📊 全流程数据完整性检查报告")
print("="*80)

def print_section_header(title):
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)

# =============================================
# 1. Raw层检查
# =============================================
print_section_header("1️⃣ Raw层检查")

raw_path = Path(config['storage']['raw_path']) / 'daily'

# 统计年、月文件夹
year_dirs = sorted([d for d in raw_path.glob('year=*') if d.is_dir()])
print(f"总年份数：{len(year_dirs)}")

total_month_files = 0
total_raw_records = 0
total_stocks = set()
date_coverage = set()
all_nan_checks = []

for y_dir in year_dirs:
    year = int(y_dir.name.split('=')[1])
    m_dirs = sorted([d for d in y_dir.glob('month=*') if d.is_dir()])
    total_month_files += len(m_dirs)
    
    for m_dir in m_dirs:
        month = int(m_dir.name.split('=')[1])
        data_file = m_dir / 'data.parquet'
        if data_file.exists():
            df = pl.read_parquet(data_file)
            total_raw_records += len(df)
            
            # 统计股票
            symbols_in_file = df['symbol_index'].unique()
            total_stocks.update(symbols_in_file)
            
            # 统计日期
            dates_in_file = df['date'].unique()
            date_coverage.update(dates_in_file)
            
            # 检查空值
            numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount']
            for col in numeric_cols:
                if col in df.columns:
                    nan_count = df[col].null_count()
                    if nan_count > 0:
                        all_nan_checks.append((year, month, col, nan_count))

print(f"总月文件数：{total_month_files}")
print(f"总记录数：{total_raw_records:,}")
print(f"总股票数：{len(total_stocks)}")

# 日期范围
min_date = min(date_coverage) if date_coverage else None
max_date = max(date_coverage) if date_coverage else None
print(f"数据范围：{min_date} 至 {max_date}")
print(f"总交易日：{len(date_coverage)}")

if all_nan_checks:
    print(f"\n⚠️  发现{len(all_nan_checks)}个NaN警告：")
    for y, m, c, cnt in all_nan_checks[:5]:
        print(f"  - {y}-{m} {c} 有 {cnt} 个NaN")
else:
    print("✅ Raw层无NaN值问题")

# =============================================
# 2. Factor层检查
# =============================================
print_section_header("2️⃣ Factor层检查")

factor_path = Path(config['storage']['factors_path']) / 'daily'

year_dirs = sorted([d for d in factor_path.glob('year=*') if d.is_dir()])
print(f"总年份数：{len(year_dirs)}")

total_month_files = 0
total_factor_records = 0
total_stocks_f = set()
date_coverage_f = set()
nan_warnings_f = []

for y_dir in year_dirs:
    year = int(y_dir.name.split('=')[1])
    m_dirs = sorted([d for d in y_dir.glob('month=*') if d.is_dir()])
    total_month_files += len(m_dirs)
    
    for m_dir in m_dirs:
        month = int(m_dir.name.split('=')[1])
        data_file = m_dir / 'data.parquet'
        if data_file.exists():
            df = pl.read_parquet(data_file)
            total_factor_records += len(df)
            
            # 统计股票和日期
            symbols_in_file = df['symbol_index'].unique()
            total_stocks_f.update(symbols_in_file)
            
            dates_in_file = df['date'].unique()
            date_coverage_f.update(dates_in_file)
            
            # 检查尾部数据（取最后10条）
            sample = df.sort('date').tail(10)
            for col in sample.columns:
                if col not in ['date', 'symbol_index', '__index_level_0__', 
                               'open', 'high', 'low', 'close', 'volume', 'amount']:
                    tail_nan = sample[col].null_count()
                    if tail_nan > 0:
                        nan_warnings_f.append((year, month, col, tail_nan))

print(f"总月文件数：{total_month_files}")
print(f"总记录数：{total_factor_records:,}")
print(f"总股票数：{len(total_stocks_f)}")

min_date_f = min(date_coverage_f) if date_coverage_f else None
max_date_f = max(date_coverage_f) if date_coverage_f else None
print(f"数据范围：{min_date_f} 至 {max_date_f}")
print(f"总交易日：{len(date_coverage_f)}")

if nan_warnings_f:
    print(f"\n⚠️  发现{len(nan_warnings_f)}个因子NaN警告：")
    for y, m, c, cnt in nan_warnings_f[:5]:
        print(f"  - {y}-{m} {c} 尾部有 {cnt} 个NaN")
else:
    print("✅ Factor层无尾部NaN问题")

# =============================================
# 3. CS层检查
# =============================================
print_section_header("3️⃣ CS层检查")

cs_path = Path(config['storage']['cs_path']) / 'daily'

year_dirs = sorted([d for d in cs_path.glob('year=*') if d.is_dir()])
print(f"总年份数：{len(year_dirs)}")

total_month_files = 0
total_cs_records = 0
total_stocks_cs = set()
date_coverage_cs = set()

for y_dir in year_dirs:
    year = int(y_dir.name.split('=')[1])
    m_dirs = sorted([d for d in y_dir.glob('month=*') if d.is_dir()])
    total_month_files += len(m_dirs)
    
    for m_dir in m_dirs:
        month = int(m_dir.name.split('=')[1])
        data_file = m_dir / 'data.parquet'
        if data_file.exists():
            df = pl.read_parquet(data_file)
            total_cs_records += len(df)
            
            # 统计股票和日期
            symbols_in_file = df['symbol_index'].unique()
            total_stocks_cs.update(symbols_in_file)
            
            dates_in_file = df['date'].unique()
            date_coverage_cs.update(dates_in_file)

print(f"总月文件数：{total_month_files}")
print(f"总记录数：{total_cs_records:,}")
print(f"总股票数：{len(total_stocks_cs)}")

min_date_cs = min(date_coverage_cs) if date_coverage_cs else None
max_date_cs = max(date_coverage_cs) if date_coverage_cs else None
print(f"数据范围：{min_date_cs} 至 {max_date_cs}")
print(f"总交易日：{len(date_coverage_cs)}")

# =============================================
# 4. 一致性检查
# =============================================
print_section_header("4️⃣ 一致性检查")

check_results = []
status_ok = True

def check_consistent(name, val1, val2):
    ok = val1 == val2
    check_results.append({"name": name, "val1": val1, "val2": val2, "ok": ok})
    if not ok:
        global status_ok
        status_ok = False

check_consistent("Raw-Factor 股票数", len(total_stocks), len(total_stocks_f))
check_consistent("Factor-CS 股票数", len(total_stocks_f), len(total_stocks_cs))
check_consistent("Raw-Factor 记录数", total_raw_records, total_factor_records)
check_consistent("Factor-CS 记录数", total_factor_records, total_cs_records)

print(f"{'检查项':<20} {'原始值':>15} {'当前值':>15} {'状态':<8}")
for res in check_results:
    ok_str = "✅ OK" if res["ok"] else "❌ Fail"
    print(f"{res['name']:<20} {res['val1']:>15} {res['val2']:>15} {ok_str:<8}")

# =============================================
# 5. 检查一个样本股票数据
# =============================================
print_section_header("5️⃣ 样本股票深度检查")

# 找一个300开头的股票
gem_stocks = [s for s in manager.get_all_symbols() if s.startswith('300')]
test_symbol = gem_stocks[0] if gem_stocks else None

if test_symbol:
    symbol_idx = manager.get_index(test_symbol)
    print(f"检查股票：{test_symbol} (index={symbol_idx})")
    
    # 加载三层数据
    # Raw层
    raw_df = None
    factor_df = None
    cs_df = None
    
    # 从Factor层加载该股票
    factor_data_all = []
    for y_dir in sorted(factor_path.glob('year=*')):
        for m_dir in sorted(y_dir.glob('month=*')):
            parq = m_dir / 'data.parquet'
            if parq.exists():
                df = pl.read_parquet(parq).filter(pl.col('symbol_index') == symbol_idx)
                if len(df) > 0:
                    factor_data_all.append(df)
    
    if factor_data_all:
        factor_df = pl.concat(factor_data_all).sort('date')
        print(f"Factor层数据量：{len(factor_df)} 条")
        
        # 检查几个因子
        print("\n最近5天的因子值示例：")
        sample = factor_df.tail(5)
        for col in ['date', 'close', 'ma5', 'ma10', 'mtm', 'mtmma', 'pdi', 'mdi', 'adx']:
            if col in sample.columns:
                print(f"  {col} : {sample[col].to_list()}")
        
        # 检查尾部是否有NaN
        print(f"\n检查尾部NaN（最后10天）：")
        tail = factor_df.tail(10)
        factor_cols = [c for c in tail.columns if c not in ['date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'symbol_index', '__index_level_0__']]
        
        has_any_nan = False
        for col in factor_cols:
            nc = tail[col].null_count()
            if nc > 0:
                print(f"  ⚠️ {col} 有 {nc} 个NaN")
                has_any_nan = True
        
        if not has_any_nan:
            print(f"  ✅ 所有因子无NaN")
    else:
        print("无Factor数据")

print("\n" + "="*80)
if status_ok:
    print("                       ✅ 全流程检查完成！数据正常！")
else:
    print("                       ❌ 发现异常数据！")
print("="*80)
