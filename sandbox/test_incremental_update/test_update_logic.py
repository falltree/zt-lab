"""
评估 dh update daily 命令的增量更新逻辑

测试目标：
1. 确认 update 是否只处理最新数据
2. 确认 update 是否执行全量重建
3. 确认 update 是否改变已存在的历史数据

注意：此测试只读取数据，不写入 storage 目录
"""

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from datetime import date, timedelta
from pathlib import Path
import polars as pl

from core.state_manager import StateManager
from core.path_guard import PathGuard

print("=" * 80)
print("评估 dh update daily 增量更新逻辑")
print("=" * 80)

# 加载状态
StateManager.load()

# 获取当前状态
raw_date = StateManager.get_last_update("raw_daily")
factor_date = StateManager.get_last_update("factor_daily")
cs_date = StateManager.get_last_update("cs_daily")

print(f"\n当前状态:")
print(f"  raw_daily: {raw_date}")
print(f"  factor_daily: {factor_date}")
print(f"  cs_daily: {cs_date}")
print(f"  today: {date.today()}")

# 分析 factor_engine.update_daily() 的逻辑
print("\n" + "=" * 80)
print("分析 FactorEngine.update_daily() 实现")
print("=" * 80)

from engines.factors import factor_engine

# 检查 update_daily 的源码
import inspect
source = inspect.getsource(factor_engine.FactorEngine.update_daily)
print("\nupdate_daily() 源码关键部分:")
print("-" * 40)

# 找出关键逻辑
lines = source.split('\n')
for i, line in enumerate(lines):
    if 'rebuild_daily' in line or 'backtrack' in line.lower():
        print(f"  Line {i}: {line.strip()}")

print("\n" + "=" * 80)
print("问题诊断")
print("=" * 80)

print("""
❌ 问题：update_daily() 调用 rebuild_daily(force=True)

这意味着：
1. update 命令会触发全量重建（处理所有股票从2014-2026的数据）
2. 不是真正的增量更新
3. 会重复计算已经正确的历史因子数据

正确的增量更新应该：
1. 只加载新增的交易日数据
2. 只计算这些新日期的因子
3. 将结果追加到因子缓存
""")

# 检查因子缓存的当前状态
print("\n" + "=" * 80)
print("因子缓存状态检查（只读，不修改）")
print("=" * 80)

factor_path = Path("/home/falltree/zt-lab/storage/factors/daily")

# 检查最新的分区
latest_partitions = sorted(factor_path.glob("year=*/month=*"), reverse=True)[:3]
print(f"\n最新的3个月份分区:")
for p in latest_partitions:
    files = list(p.glob("*.parquet"))
    if files:
        df = pl.read_parquet(files[0])
        max_date = df['date'].max()
        min_date = df['date'].min()
        count = len(df)
        print(f"  {p.name}: {count:,} 条, {min_date} ~ {max_date}")

# 检查 2026-04 分区是否存在
p_2026_04 = factor_path / "year=2026/month=04"
if p_2026_04.exists():
    files = list(p_2026_04.glob("*.parquet"))
    if files:
        df = pl.read_parquet(files[0])
        max_date = df['date'].max()
        print(f"\n2026-04 分区最新日期: {max_date}")
else:
    print("\n❌ 2026-04 分区不存在")

# 检查 2026-05 分区是否存在
p_2026_05 = factor_path / "year=2026/month=05"
if p_2026_05.exists():
    files = list(p_2026_05.glob("*.parquet"))
    if files:
        df = pl.read_parquet(files[0])
        count = len(df)
        max_date = df['date'].max()
        print(f"2026-05 分区: {count:,} 条, 最新日期: {max_date}")
else:
    print("2026-05 分区不存在 (正常，因为还没运行 update)")

print("\n" + "=" * 80)
print("结论")
print("=" * 80)
print("""
当前 dh update daily 命令的实现存在设计问题：

1. 它调用 rebuild_daily() 执行全量重建
2. 这会处理所有股票从2014年到2026年的数据
3. 正确的增量更新应该只处理新增的交易日

需要修复为真正的增量更新逻辑：
- 只加载 raw_daily 中新增的交易日
- 只计算这些新日期的因子
- 追加到因子缓存，而不是覆盖
""")
