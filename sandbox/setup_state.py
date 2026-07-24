#!/usr/bin/env python3
"""
检查当前数据最新日期并设置 StateManager
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from core.state_manager import StateManager
from pathlib import Path
import polars as pl
from engines.raw.incremental_loader import get_latest_date_in_storage

print("=" * 80)
print("检查当前数据状态")
print("=" * 80)

print("\n1. 检查 raw_daily 最新日期：")
raw_latest = get_latest_date_in_storage("daily")
print(f"   raw_daily 最新日期：{raw_latest}")

print("\n2. 检查 factors_daily 最新日期：")
factor_path = Path("/home/falltree/zt-lab/storage/factors/daily")
factor_latest = None
if factor_path.exists():
    all_dates = []
    for year_dir in sorted(factor_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                all_dates.extend(df["date"].unique())
    if all_dates:
        factor_latest = max(all_dates)
        print(f"   factors_daily 最新日期：{factor_latest}")
    else:
        print("   factors_daily 没有数据")

print("\n3. 检查 cs_daily 最新日期：")
cs_path = Path("/home/falltree/zt-lab/storage/cs/daily")
cs_latest = None
if cs_path.exists():
    all_dates = []
    for year_dir in sorted(cs_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                all_dates.extend(df["date"].unique())
    if all_dates:
        cs_latest = max(all_dates)
        print(f"   cs_daily 最新日期：{cs_latest}")
    else:
        print("   cs_daily 没有数据")

print("\n4. 当前 StateManager：")
StateManager.load()
print(f"   raw_daily:    {StateManager.get_last_update('raw_daily')}")
print(f"   factor_daily: {StateManager.get_last_update('factor_daily')}")
print(f"   cs_daily:     {StateManager.get_last_update('cs_daily')}")
print(f"   datahub:      {StateManager.get_last_update('datahub')}")

print("\n5. 设置合理的 StateManager 值：")
# 设置 raw, factor, cs 都用 raw 的最新日期
if raw_latest:
    StateManager.set_last_update("raw_daily", raw_latest.isoformat())
    if factor_latest:
        StateManager.set_last_update("factor_daily", factor_latest.isoformat())
    if cs_latest:
        StateManager.set_last_update("cs_daily", cs_latest.isoformat())
    from datetime import date
    StateManager.set_last_update("datahub", date.today().isoformat())
    StateManager.save()
    print("   ✓ StateManager 已更新")
    print(f"   raw_daily:    {raw_latest}")
    print(f"   factor_daily: {factor_latest or raw_latest}")
    print(f"   cs_daily:     {cs_latest or raw_latest}")
    print(f"   datahub:      {date.today()}")
else:
    print("   ✗ raw_daily 没有数据")
