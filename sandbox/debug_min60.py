#!/usr/bin/env python3
"""
调试min60增量计算的问题
"""
import sys
from pathlib import Path
from datetime import date, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from engines.factors.factor_state import FactorStateCache, incremental_compute_symbol
from engines.incremental.update_engine import get_all_affected_dates, get_affected_partitions, worker_compute_single
from engines.factors.validated_factor_calculator import get_calculator


def test_min60_incremental():
    """测试min60增量计算"""
    freq = "min60"
    symbol = "600506"  # 有问题的股票
    target_date = date(2026, 5, 22)
    
    # ===== 1. 模拟全量计算，得到正确答案 =====
    print("===== 全量计算 =====")
    raw_path = PathGuard.get_raw_path(freq)
    all_df_parts = []
    
    # 加载足够的历史数据
    for year, month in [(2026, 4), (2026, 5)]:
        partition_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if not partition_path.exists():
            continue
        try:
            df = pl.scan_parquet(partition_path)
            df = df.filter(pl.col("symbol") == symbol)
            df = df.collect()
            if len(df) > 0:
                all_df_parts.append(df)
        except Exception as e:
            print(f"Error: {e}")
            continue
    
    if not all_df_parts:
        print("No data")
        return
    
    df_all = pl.concat(all_df_parts, rechunk=True)
    df_all = df_all.sort("datetime")
    print(f"全量数据: {len(df_all)} 行")
    
    # 全量计算
    calc = get_calculator()
    df_factor_full = calc.compute_all_factors(df_all)
    
    # 筛选2026-05-22的数据
    df_22 = df_factor_full.filter(
        pl.col("datetime").dt.date() == target_date
    ).sort("datetime")
    print(f"\n全量计算2026-05-22: {len(df_22)} 条")
    for row in df_22.iter_rows(named=True):
        time_str = str(row['datetime'])[11:16]
        print(f"  {time_str}: dif={row['dif']:.4f}, dea={row['dea']:.4f}, adx={row['adx']:.4f}")
    
    # ===== 2. 模拟增量计算 =====
    print("\n===== 增量计算 =====")
    
    # 模拟warmup：所有5月22日之前的日期
    warmup_dates = []
    current = date(2026, 1, 1)
    while current < target_date:
        warmup_dates.append(current)
        current += timedelta(days=1)
    new_dates = [target_date]
    
    print(f"Warmup dates: {len(warmup_dates)} 天")
    print(f"New dates: {new_dates}")
    
    # 加载warmup数据
    warmup_parts = []
    time_col = "datetime"
    warmup_partitions = get_affected_partitions(warmup_dates)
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
            print(f"Error: {e}")
            continue
    
    warmup_df = pl.concat(warmup_parts, rechunk=True)
    warmup_df = warmup_df.sort("datetime")
    print(f"\nWarmup数据: {len(warmup_df)} 条")
    warmup_dates_unique = sorted(warmup_df["datetime"].dt.date().unique())
    print(f"Warmup包含日期: {[str(d) for d in warmup_dates_unique]}")
    
    # 最后几条warmup数据
    print("\nWarmup最后几条:")
    for row in warmup_df.tail(10).iter_rows(named=True):
        time_str = str(row['datetime'])[11:16]
        print(f"  {row['datetime']}: close={row['close']}")
    
    # 初始化状态
    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, warmup_df)
    print(f"\n状态初始化后:")
    print(f"  last_date: {state.last_date}")
    print(f"  prev_close: {state.prev_close}")
    print(f"  ema12: {state.ema12:.4f}")
    print(f"  ema26: {state.ema26:.4f}")
    print(f"  dea: {state.dea:.4f}")
    print(f"  bar_count: {state.bar_count}")
    
    # 加载新数据 (22号)
    new_parts = []
    new_partitions = get_affected_partitions(new_dates)
    for year, month in new_partitions:
        partition_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if not partition_path.exists():
            continue
        try:
            df = pl.scan_parquet(partition_path)
            df = df.filter(pl.col("symbol") == symbol)
            df = df.filter(pl.col("datetime").dt.date().is_in(new_dates))
            df = df.collect()
            if len(df) > 0:
                new_parts.append(df)
        except Exception as e:
            print(f"Error: {e}")
            continue
    
    new_bars = pl.concat(new_parts, rechunk=True)
    new_bars = new_bars.sort("datetime")
    print(f"\n新数据: {len(new_bars)} 条")
    for row in new_bars.iter_rows(named=True):
        time_str = str(row['datetime'])[11:16]
        print(f"  {row['datetime']}: close={row['close']}")
    
    # 增量计算
    df_incr = incremental_compute_symbol(symbol, state, new_bars)
    print(f"\n增量计算结果:")
    for row in df_incr.iter_rows(named=True):
        time_str = str(row['datetime'])[11:16]
        print(f"  {time_str}: dif={row['dif']:.4f}, dea={row['dea']:.4f}, adx={row['adx']:.4f}")


if __name__ == "__main__":
    test_min60_incremental()
