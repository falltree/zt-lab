#!/usr/bin/env python3
"""
调试warmup数据加载的完整性
"""
import sys
from pathlib import Path
from datetime import date, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.incremental.update_engine import get_all_trading_days, get_all_affected_dates, get_affected_partitions


def debug_warmup_dates():
    """调试warmup日期"""
    freq = "min60"
    new_dates = [date(2026, 5, 22)]
    warmup_days = 260
    
    print("===== 调试 =====")
    print(f"freq: {freq}")
    print(f"new_dates: {new_dates}")
    print(f"warmup_days: {warmup_days}")
    
    # 获取交易日历
    trading_days = get_all_trading_days(freq)
    print(f"\n获取到的交易日历: {len(trading_days)} 天")
    print(f"最后几天: {trading_days[-10:]}")
    
    # 计算all_affected_dates
    all_affected_dates = get_all_affected_dates(new_dates, warmup_days, freq)
    print(f"\nall_affected_dates: {len(all_affected_dates)} 天")
    print(f"最后几天: {all_affected_dates[-10:]}")
    
    # 区分warmup和new
    warmup_dates = [d for d in all_affected_dates if d not in new_dates]
    print(f"\nwarmup_dates: {len(warmup_dates)} 天")
    print(f"最后几天: {warmup_dates[-10:]}")
    
    # 检查warmup_dates是否包含5月19,20,21日
    check_dates = [date(2026, 5, 19), date(2026, 5, 20), date(2026, 5, 21)]
    print(f"\n检查关键日期:")
    for d in check_dates:
        print(f"  {d}: {'在warmup_dates中' if d in warmup_dates else '不在warmup_dates中!'}")
    
    # 检查受影响分区
    warmup_partitions = get_affected_partitions(warmup_dates)
    print(f"\nWarmup分区: {len(warmup_partitions)} 个")
    print(f"{warmup_partitions}")
    
    # 加载一只股票的warmup数据，看看完整性
    symbol = "600506"
    print(f"\n===== 检查股票 {symbol} 的warmup数据 =====")
    
    raw_path = PathGuard.get_raw_path(freq)
    time_col = "datetime"
    
    # 从受影响的warmup分区中加载
    warmup_parts = []
    for year, month in warmup_partitions:
        partition_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if not partition_path.exists():
            continue
        try:
            df = pl.scan_parquet(partition_path)
            df = df.filter(pl.col("symbol") == symbol)
            df = df.filter(pl.col("datetime").dt.date().is_in(warmup_dates))
            df = df.collect()
            if len(df) > 0:
                warmup_parts.append(df)
        except Exception as e:
            print(f"Error loading {year}-{month}: {e}")
            continue
    
    if warmup_parts:
        warmup_df = pl.concat(warmup_parts, rechunk=True)
        warmup_df = warmup_df.sort("datetime")
        print(f"\n通过warmup_dates筛选的数据: {len(warmup_df)} 条")
        warmup_unique_dates = sorted(warmup_df["datetime"].dt.date().unique())
        print(f"包含日期: {len(warmup_unique_dates)} 个")
        print(f"最后几天: {warmup_unique_dates[-10:]}")
        
        print(f"\n最后10条数据:")
        for row in warmup_df.tail(10).iter_rows(named=True):
            print(f"  {row['datetime']}: close={row['close']}")
    
    # 对比：直接加载所有5月22日之前的数据
    print(f"\n===== 直接加载所有5月22日之前的数据 =====")
    all_warmup_parts = []
    for year, month in [(2026, 4), (2026, 5)]:
        partition_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if not partition_path.exists():
            continue
        try:
            df = pl.scan_parquet(partition_path)
            df = df.filter(pl.col("symbol") == symbol)
            df = df.filter(pl.col("datetime").dt.date() < date(2026, 5, 22))
            df = df.collect()
            if len(df) > 0:
                all_warmup_parts.append(df)
        except Exception as e:
            print(f"Error loading {year}-{month}: {e}")
            continue
    
    if all_warmup_parts:
        all_warmup_df = pl.concat(all_warmup_parts, rechunk=True)
        all_warmup_df = all_warmup_df.sort("datetime")
        print(f"直接加载的数据: {len(all_warmup_df)} 条")
        all_unique_dates = sorted(all_warmup_df["datetime"].dt.date().unique())
        print(f"包含日期: {len(all_unique_dates)} 个")
        print(f"最后几天: {all_unique_dates[-10:]}")
        
        print(f"\n最后10条数据:")
        for row in all_warmup_df.tail(10).iter_rows(named=True):
            print(f"  {row['datetime']}: close={row['close']}")


if __name__ == "__main__":
    debug_warmup_dates()
