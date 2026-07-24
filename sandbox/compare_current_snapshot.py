#!/usr/bin/env python3
"""
对比当前数据和快照数据
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from datetime import date


def compare_data():
    print(f"{'='*80}")
    print(f"对比当前数据和快照数据")
    print(f"{'='*80}")

    symbol = "000683"

    # 当前数据
    current_path = Path("/home/falltree/zt-lab/storage/factors/daily/year=2026/month=05/data.parquet")
    df_current = pl.read_parquet(current_path)
    df_current = df_current.filter(pl.col("symbol") == symbol)
    df_current = df_current.sort("date")

    print(f"\n[当前数据]")
    print(f"行数: {len(df_current)}")
    print(f"日期: {df_current['date'].to_list()}")

    # 快照数据
    snapshot_path = Path("/home/falltree/zt-lab/storage/snapshots/factor_daily_20260520_025453/year=2026/month=05/data.parquet")
    df_snapshot = pl.read_parquet(snapshot_path)
    df_snapshot = df_snapshot.filter(pl.col("symbol") == symbol)
    df_snapshot = df_snapshot.sort("date")

    print(f"\n[快照数据]")
    print(f"行数: {len(df_snapshot)}")
    print(f"日期: {df_snapshot['date'].to_list()}")

    # 对比5月20日的因子值
    print(f"\n[对比5月20日因子值]")
    df_current_520 = df_current.filter(pl.col("date") == date(2026, 5, 20))
    df_snapshot_520 = df_snapshot.filter(pl.col("date") == date(2026, 5, 20))

    if len(df_current_520) == 0 or len(df_snapshot_520) == 0:
        print(f"⚠️ 缺少5月20日数据")
        return

    print(f"\n当前数据5月20日: {len(df_current_520)} 行")
    print(f"快照数据5月20日: {len(df_snapshot_520)} 行")

    # 对比几个关键因子
    cols = ["zl12", "zl6", "zl3", "zl1", "dif", "dea", "rsi1"]
    print(f"\n因子对比:")
    for col in cols:
        if col in df_current_520.columns and col in df_snapshot_520.columns:
            v1 = df_current_520[col].item()
            v2 = df_snapshot_520[col].item()
            diff = abs(float(v1) - float(v2))
            if diff > 1e-5:
                print(f"  {col:10s}: 当前={v1:.4f}, 快照={v2:.4f}, 差异={diff:.6f} ❌")
            else:
                print(f"  {col:10s}: 当前={v1:.4f}, 快照={v2:.4f}, 一致 ✓")


if __name__ == "__main__":
    compare_data()
