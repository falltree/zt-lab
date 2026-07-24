#!/usr/bin/env python3
"""
检查update的合并逻辑：
- 已有因子数据（5月19日及以前）如何处理？
- 新增日期（5月20-22日）的旧数据会被覆盖吗？
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from datetime import date


def check_merge_logic():
    """检查合并逻辑"""
    print(f"{'='*80}")
    print(f"检查update合并逻辑")
    print(f"{'='*80}")

    freq = 'daily'
    symbol = "000683"

    # 模拟场景：
    # 1. 已有因子数据：5月19日及以前
    # 2. 新增因子数据：5月20-22日（通过递推计算）
    # 3. 问题：如果分区中已有5月20-22日的旧数据，会被覆盖吗？

    factor_path = PathGuard.get_factor_path(freq)

    # 加载5月分区（可能包含5月19日及以前的正确数据，也可能有5月20-22的旧数据）
    print(f"\n[1] 加载5月分区数据...")
    p_path = Path(factor_path) / "year=2026" / "month=05" / "data.parquet"

    if p_path.exists():
        df_existing = pl.read_parquet(p_path)
        df_existing = df_existing.filter(pl.col("symbol") == symbol)
        df_existing = df_existing.sort("date")
        print(f"✓ 5月分区中 {symbol} 数据: {len(df_existing)} 行")
        print(f"  日期范围: {df_existing['date'].min()} ~ {df_existing['date'].max()}")
    else:
        print(f"❌ 5月分区不存在")
        return

    # 模拟新增数据（通过递推计算的结果）
    print(f"\n[2] 模拟新增数据...")
    new_dates = [date(2026, 5, 20), date(2026, 5, 21), date(2026, 5, 22)]
    df_new = pl.DataFrame({
        "symbol": [symbol] * 3,
        "date": new_dates,
        "year": [2026] * 3,
        "month": [5] * 3,
        "zl12": [1000.0, 2000.0, 3000.0],  # 新计算的因子值
    })
    print(f"✓ 新增数据: {len(df_new)} 行")
    print(f"  日期: {[str(d) for d in new_dates]}")

    # 检查：5月分区中是否包含5月20-22的数据？
    print(f"\n[3] 检查是否有冲突日期...")
    existing_dates = df_existing["date"].to_list()
    new_only_dates = [d for d in new_dates if d not in existing_dates]
    conflict_dates = [d for d in new_dates if d in existing_dates]

    if conflict_dates:
        print(f"⚠️ 冲突日期: {[str(d) for d in conflict_dates]}")
        print(f"   这些日期的旧数据会被覆盖")
    else:
        print(f"✓ 无冲突日期，所有新增日期都是新的")

    # 模拟合并
    print(f"\n[4] 模拟合并逻辑...")
    df_combined = pl.concat([df_existing, df_new], rechunk=True)
    df_combined = df_combined.sort(["symbol", "date"])
    df_combined = df_combined.unique(subset=["symbol", "date"], keep="last")

    print(f"✓ 合并后: {len(df_combined)} 行")

    # 检查合并后的日期
    print(f"\n[5] 检查合并后的日期...")
    final_dates = df_combined["date"].to_list()
    may_dates = [d for d in final_dates if d.month == 5 and d.year == 2026]
    print(f"  5月日期: {len(may_dates)} 天")
    print(f"  日期: {[str(d) for d in may_dates]}")

    # 检查：5月20-22日的因子值是新计算的还是旧的？
    print(f"\n[6] 检查关键日期的因子值...")
    for d in may_dates:
        row = df_combined.filter(pl.col("date") == d)
        if len(row) > 0:
            zl12 = row["zl12"].item()
            print(f"  {d}: zl12 = {zl12}")


if __name__ == "__main__":
    check_merge_logic()
