#!/usr/bin/env python3
"""
检查当前因子数据的重复情况
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard


def check_duplicates():
    """检查因子数据的重复情况"""
    print(f"{'='*80}")
    print(f"检查因子数据重复情况")
    print(f"{'='*80}")

    freq = 'daily'
    factor_path = PathGuard.get_factor_path(freq)

    # 加载5月分区
    p_path = Path(factor_path) / "year=2026" / "month=05" / "data.parquet"

    if p_path.exists():
        df = pl.read_parquet(p_path)
        print(f"\n[1] 5月分区总数据: {len(df)} 行")

        # 检查重复
        print(f"\n[2] 检查重复...")
        duplicate_check = df.group_by(["symbol", "date"]).agg(
            pl.count("symbol").alias("count")
        ).filter(pl.col("count") > 1)

        if len(duplicate_check) > 0:
            print(f"⚠️ 发现 {len(duplicate_check)} 个日期有重复数据:")
            print(duplicate_check.sort(["symbol", "date"]).head(20))
        else:
            print(f"✓ 无重复数据")

        # 检查000683的详细情况
        print(f"\n[3] 000683详细情况...")
        df_000683 = df.filter(pl.col("symbol") == "000683").sort("date")
        print(f"数据行数: {len(df_000683)}")
        print(f"日期: {df_000683['date'].to_list()}")

        # 检查每个日期的重复
        dup_000683 = df_000683.group_by("date").agg(
            pl.count("symbol").alias("count")
        )
        print(f"\n每个日期的记录数:")
        print(dup_000683)


if __name__ == "__main__":
    check_duplicates()
