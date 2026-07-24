"""
系统检查数据完整性 - 只读取，不修改
检查：raw_daily、factors_daily、cs_daily 的一致性
"""

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from datetime import date
from pathlib import Path
import polars as pl

from core.state_manager import StateManager
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("data_check", "datahub")

print("=" * 80)
print("系统数据完整性检查 - 只读模式")
print("=" * 80)

# 1. 检查状态管理器
print("\n[1/5] 检查状态管理器 StateManager")
print("-" * 60)
StateManager.load()
raw_date = StateManager.get_last_update("raw_daily")
factor_date = StateManager.get_last_update("factor_daily")
cs_date = StateManager.get_last_update("cs_daily")
datahub_date = StateManager.get_last_update("datahub")

print(f"  raw_daily:      {raw_date}")
print(f"  factor_daily:   {factor_date}")
print(f"  cs_daily:       {cs_date}")
print(f"  datahub:        {datahub_date}")

# 2. 检查 raw_daily 存储目录
print("\n[2/5] 检查 raw_daily 存储目录")
print("-" * 60)
raw_path = Path("/home/falltree/zt-lab/storage/raw/daily")
if not raw_path.exists():
    print(f"  ❌ {raw_path} 不存在")
else:
    print(f"  ✓ {raw_path} 存在")

    # 列出年份目录
    year_dirs = sorted(raw_path.glob("year=*"))
    print(f"  年份目录: {len(year_dirs)} 个")
    for yd in year_dirs:
        print(f"    {yd.name}")

    # 获取所有日期
    all_raw_dates = set()
    for yd in year_dirs:
        for md in sorted(yd.glob("month=*")):
            for pf in md.glob("*.parquet"):
                df = pl.read_parquet(pf)
                all_raw_dates.update(df['date'].unique())

    all_raw_dates_sorted = sorted(all_raw_dates)
    print(f"\n  raw_daily 总日期数: {len(all_raw_dates_sorted)}")
    print(f"  最早日期: {all_raw_dates_sorted[0]}")
    print(f"  最新日期: {all_raw_dates_sorted[-1]}")

# 3. 检查 factors_daily 存储目录
print("\n[3/5] 检查 factors_daily 存储目录")
print("-" * 60)
factor_path = Path("/home/falltree/zt-lab/storage/factors/daily")
if not factor_path.exists():
    print(f"  ❌ {factor_path} 不存在")
else:
    print(f"  ✓ {factor_path} 存在")

    # 列出年份目录
    year_dirs = sorted(factor_path.glob("year=*"))
    print(f"  年份目录: {len(year_dirs)} 个")
    for yd in year_dirs:
        print(f"    {yd.name}")

    # 获取所有日期
    all_factor_dates = set()
    for yd in year_dirs:
        for md in sorted(yd.glob("month=*")):
            for pf in md.glob("*.parquet"):
                df = pl.read_parquet(pf)
                all_factor_dates.update(df['date'].unique())

    all_factor_dates_sorted = sorted(all_factor_dates)
    print(f"\n  factors_daily 总日期数: {len(all_factor_dates_sorted)}")
    print(f"  最早日期: {all_factor_dates_sorted[0]}")
    print(f"  最新日期: {all_factor_dates_sorted[-1]}")

# 4. 检查 cs_daily 存储目录
print("\n[4/5] 检查 cs_daily 存储目录")
print("-" * 60)
cs_path = Path("/home/falltree/zt-lab/storage/cs/daily")
if not cs_path.exists():
    print(f"  ❌ {cs_path} 不存在")
else:
    print(f"  ✓ {cs_path} 存在")

    # 列出年份目录
    year_dirs = sorted(cs_path.glob("year=*"))
    print(f"  年份目录: {len(year_dirs)} 个")
    for yd in year_dirs:
        print(f"    {yd.name}")

    # 获取所有日期
    all_cs_dates = set()
    for yd in year_dirs:
        for md in sorted(yd.glob("month=*")):
            for pf in md.glob("*.parquet"):
                df = pl.read_parquet(pf)
                all_cs_dates.update(df['date'].unique())

    all_cs_dates_sorted = sorted(all_cs_dates)
    print(f"\n  cs_daily 总日期数: {len(all_cs_dates_sorted)}")
    print(f"  最早日期: {all_cs_dates_sorted[0]}")
    print(f"  最新日期: {all_cs_dates_sorted[-1]}")

# 5. 对比三者的日期范围
print("\n[5/5] 日期范围对比")
print("-" * 60)

if 'all_raw_dates_sorted' in locals() and 'all_factor_dates_sorted' in locals() and 'all_cs_dates_sorted' in locals():
    raw_set = set(all_raw_dates_sorted)
    factor_set = set(all_factor_dates_sorted)
    cs_set = set(all_cs_dates_sorted)

    print(f"  raw_daily 日期数:    {len(raw_set)}")
    print(f"  factors_daily 日期数: {len(factor_set)}")
    print(f"  cs_daily 日期数:      {len(cs_set)}")

    # 检查缺失的日期
    missing_in_factor = raw_set - factor_set
    missing_in_cs = raw_set - cs_set

    if missing_in_factor:
        print(f"\n  ⚠️ raw_daily 有但 factors_daily 没有的日期: {len(missing_in_factor)} 个")
        print(f"    {sorted(missing_in_factor)[:10]}")  # 只显示前10个
        if len(missing_in_factor) > 10:
            print(f"    ... 还有 {len(missing_in_factor) - 10} 个")

    if missing_in_cs:
        print(f"\n  ⚠️ raw_daily 有但 cs_daily 没有的日期: {len(missing_in_cs)} 个")
        print(f"    {sorted(missing_in_cs)[:10]}")
        if len(missing_in_cs) > 10:
            print(f"    ... 还有 {len(missing_in_cs) - 10} 个")

    # 检查数据连续性
    print("\n  检查2026年数据完整性:")
    raw_2026 = [d for d in all_raw_dates_sorted if d.year == 2026]
    factor_2026 = [d for d in all_factor_dates_sorted if d.year == 2026]
    cs_2026 = [d for d in all_cs_dates_sorted if d.year == 2026]

    print(f"    raw_daily 2026年: {len(raw_2026)} 个交易日")
    print(f"      {raw_2026[0]} ~ {raw_2026[-1]}")
    print(f"    factors_daily 2026年: {len(factor_2026)} 个交易日")
    print(f"      {factor_2026[0]} ~ {factor_2026[-1]}")
    print(f"    cs_daily 2026年: {len(cs_2026)} 个交易日")
    print(f"      {cs_2026[0]} ~ {cs_2026[-1]}")

print("\n" + "=" * 80)
print("检查完成")
print("=" * 80)
