#!/usr/bin/env python3
"""
检查因子引擎的 Polars + 连续计算 + 按月写出 流程
验证：
1. 使用 Polars 而不是 Pandas
2. 连续时间块计算（加载全量历史数据）
3. 按月写出分区数据
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 100)
print(" " * 25 + "因子引擎 Polars + 连续计算 + 按月写出 验证")
print("=" * 100)
print()

# 1. 检查 Polars 使用情况
print("[1/5] 检查 Polars 使用情况...")
import ast

factor_engine_path = os.path.join(os.path.dirname(__file__), "..", "engines", "factor", "factor_engine.py")

with open(factor_engine_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 检查是否有 pandas 导入
has_pandas_import = 'import pandas' in content or 'from pandas' in content
has_polars_import = 'import polars' in content or 'from polars' in content
has_pl_usage = 'pl.' in content

print(f"  - 包含 pandas 导入: {'✗ 是 (错误!)' if has_pandas_import else '✓ 否 (正确)'}")
print(f"  - 包含 polars 导入: {'✓ 是 (正确)' if has_polars_import else '✗ 否 (错误!)'}")
print(f"  - 包含 pl. API 使用: {'✓ 是 (正确)' if has_pl_usage else '✗ 否 (错误!)'}")

# 检查关键 Polars API
key_apis = [
    ('pl.read_parquet', '读取 Parquet 文件'),
    ('pl.concat', '合并 DataFrame'),
    ('pl.DataFrame', '创建 DataFrame'),
    ('df.group_by', '按列分组'),
    ('df.with_columns', '添加列'),
    ('df.sort', '排序'),
]

print()
print("  Polars API 使用检查:")
for api, desc in key_apis:
    if api in content:
        print(f"    ✓ {api:<25} - {desc}")
    else:
        print(f"    ✗ {api:<25} - {desc} (未找到!)")

print()

# 2. 检查连续时间计算
print("[2/5] 检查连续时间块计算...")
print()

# 检查 _load_stock_data_for_symbols 函数
if '_load_stock_data_for_symbols' in content:
    print("  ✓ 函数 _load_stock_data_for_symbols 存在")
    print("    功能: 加载指定股票的所有历史数据（连续时间序列）")

    # 检查关键逻辑
    has_concat = 'pl.concat(all_data' in content
    has_sort = '.sort(["symbol",' in content or '.sort(["date",' in content

    print(f"    ✓ 使用 pl.concat 合并多个月份数据: {'是' if has_concat else '否'}")
    print(f"    ✓ 按 symbol + time 排序确保连续性: {'是' if has_sort else '否'}")
else:
    print("  ✗ 函数 _load_stock_data_for_symbols 不存在!")

print()

# 3. 检查按月写出
print("[3/5] 检查按月写出分区...")
print()

if '_save_by_month_partition' in content:
    print("  ✓ 函数 _save_by_month_partition 存在")
    print("    功能: 按 year/month 分组并写出到不同目录")

    # 检查关键逻辑
    has_group_by = 'df.group_by(["year", "month"])' in content
    has_year_month = '.dt.year().alias("year")' in content and '.dt.month().alias("month")' in content
    has_zstd = 'compression="zstd"' in content or "compression='zstd'" in content

    print(f"    ✓ 使用 df.group_by([\"year\", \"month\"]): {'是' if has_group_by else '否'}")
    print(f"    ✓ 从日期列提取 year/month: {'是' if has_year_month else '否'}")
    print(f"    ✓ 使用 zstd 压缩: {'是' if has_zstd else '否'}")
else:
    print("  ✗ 函数 _save_by_month_partition 不存在!")

print()

# 4. 检查完整流程
print("[4/5] 检查完整计算流程...")
print()

# 读取 rebuild_daily 函数
lines = content.split('\n')
in_rebuild_daily = False
rebuild_daily_lines = []

for line in lines:
    if 'def rebuild_daily' in line:
        in_rebuild_daily = True
    elif in_rebuild_daily:
        if line.strip().startswith('def ') and 'def rebuild_daily' not in line:
            break
        rebuild_daily_lines.append(line)

rebuild_daily_code = '\n'.join(rebuild_daily_lines)

print("  rebuild_daily 流程:")
print("    1. _load_stock_data_for_symbols() 加载连续数据")
print("    2. calculator.compute_all_factors() 计算所有因子")
print("    3. _save_by_month_partition() 按月写出")

# 检查流程调用
has_load_call = '_load_stock_data_for_symbols' in rebuild_daily_code
has_compute_call = 'compute_all_factors' in rebuild_daily_code
has_save_call = '_save_by_month_partition' in rebuild_daily_code

print(f"    ✓ 调用 _load_stock_data_for_symbols: {'是' if has_load_call else '否'}")
print(f"    ✓ 调用 calculator.compute_all_factors: {'是' if has_compute_call else '否'}")
print(f"    ✓ 调用 _save_by_month_partition: {'是' if has_save_call else '否'}")

print()

# 5. 检查并行处理
print("[5/5] 检查并行处理配置...")
print()

# 检查 ProcessPoolExecutor
has_parallel = 'ProcessPoolExecutor' in content
has_n_workers = 'N_WORKERS' in content or 'max_workers' in content

print(f"  ✓ 使用 ProcessPoolExecutor: {'是' if has_parallel else '否'}")
print(f"  ✓ 配置并行工作数: {'是' if has_n_workers else '否'}")

# 检查 N_WORKERS 配置
import re
n_workers_match = re.search(r'N_WORKERS\s*=\s*(\d+)', content)
if n_workers_match:
    n_workers = n_workers_match.group(1)
    print(f"    并行工作进程数: {n_workers}")
    if int(n_workers) <= 5:
        print(f"    ✓ 符合要求（不超过5）")
    else:
        print(f"    ✗ 超过5，可能导致资源竞争")

print()

# 总结
print("=" * 100)
print(" " * 35 + "验证结果总结")
print("=" * 100)
print()

checks = [
    ("使用 Polars", not has_pandas_import and has_polars_import),
    ("连续时间块计算", has_concat and has_sort),
    ("按月写出分区", has_group_by and has_year_month),
    ("完整流程调用", has_load_call and has_compute_call and has_save_call),
    ("并行处理配置", has_parallel and has_n_workers),
]

all_passed = True
for check_name, passed in checks:
    status = "✓ 通过" if passed else "✗ 失败"
    print(f"  {status:<10} {check_name}")
    if not passed:
        all_passed = False

print()
if all_passed:
    print("  🎉 所有检查通过！因子引擎使用正确的架构:")
    print("     ✓ Polars 数据处理")
    print("     ✓ 连续时间块计算（加载全量历史 → 计算 → 按月写出）")
    print("     ✓ 分区写出到 year=YYYY/month=MM/")
    print("     ✓ 并行处理优化")
else:
    print("  ⚠️ 部分检查未通过，请检查配置")

print()
print("=" * 100)
