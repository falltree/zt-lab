#!/usr/bin/env python3
"""
详细检查EMA计算
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from core.tdx import tdx_ema


def manual_ema(close_arr, period):
    """手动计算EMA"""
    alpha = 2.0 / (period + 1)
    ema = np.zeros(len(close_arr))
    ema[0] = close_arr[0]
    for i in range(1, len(close_arr)):
        ema[i] = alpha * close_arr[i] + (1 - alpha) * ema[i-1]
    return ema


def check_ema():
    """检查EMA计算"""
    print(f"{'='*80}")
    print(f"检查EMA计算")
    print(f"{'='*80}")

    symbol = "000683"

    # 加载warmup数据（到5月19日）
    raw_path = PathGuard.get_raw_path('daily')
    df_raw = pl.DataFrame()

    for year, month in [(2025, 4), (2025, 5), (2025, 6), (2025, 7), (2025, 8), (2025, 9),
                        (2025, 10), (2025, 11), (2025, 12),
                        (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_part = df_part.filter(pl.col("date") <= date(2026, 5, 19))
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    df_raw = df_raw.sort("date")
    print(f"\nWarmup数据: {len(df_raw)} 行")

    close_arr = df_raw["close"].to_numpy()
    print(f"最后10个收盘价: {close_arr[-10:]}")

    # 1. 用手动方法计算EMA12
    print(f"\n[1] 手动计算EMA12...")
    manual_ema12 = manual_ema(close_arr, 12)
    print(f"最后5个EMA12: {manual_ema12[-5:]}")
    print(f"最后EMA12: {manual_ema12[-1]}")

    # 2. 用tdx_ema计算
    print(f"\n[2] tdx_ema计算EMA12...")
    tdx_ema12 = tdx_ema(close_arr, 12)
    print(f"最后5个EMA12: {tdx_ema12[-5:]}")
    print(f"最后EMA12: {tdx_ema12[-1]}")

    # 3. 对比
    print(f"\n[3] 对比...")
    print(f"手动EMA12: {manual_ema12[-1]}")
    print(f"tdx_ema12: {tdx_ema12[-1]}")
    print(f"差异: {abs(manual_ema12[-1] - tdx_ema12[-1])}")

    # 4. 计算到5月21日的EMA12（用于和缓存对比）
    print(f"\n[4] 计算到5月21日的EMA12...")
    close_521 = df_raw.filter(pl.col("date") <= date(2026, 5, 21))["close"].to_numpy()
    ema12_521 = manual_ema(close_521, 12)
    print(f"5月21日EMA12: {ema12_521[-1]}")

    # 5. 计算到5月22日的EMA12（用于和增量计算对比）
    close_522 = df_raw.filter(pl.col("date") <= date(2026, 5, 22))["close"].to_numpy()
    ema12_522 = manual_ema(close_522, 12)
    print(f"5月22日EMA12: {ema12_522[-1]}")

    # 6. 增量计算5月22日的EMA12
    print(f"\n[5] 增量计算5月22日的EMA12...")
    last_close = close_521[-1]
    curr_close = 7.63  # 5月22日收盘价
    alpha = 2.0 / (12 + 1)
    incr_ema12 = alpha * curr_close + (1 - alpha) * ema12_521[-1]
    print(f"基于5月21日EMA12={ema12_521[-1]}，增量计算5月22日EMA12={incr_ema12}")

    # 7. 加载缓存状态
    print(f"\n[6] 加载缓存状态...")
    from engines.factors.factor_state import FactorStateCache
    cache = FactorStateCache('daily')
    cache.load()
    state = cache.get_state(symbol)
    print(f"缓存EMA12: {state.ema12}")

    print(f"\n[7] 总结...")
    print(f"  手动计算5月21日EMA12: {ema12_521[-1]}")
    print(f"  手动计算5月22日EMA12: {ema12_522[-1]}")
    print(f"  增量计算5月22日EMA12: {incr_ema12}")
    print(f"  缓存EMA12: {state.ema12}")

    print(f"\n  缓存EMA12应该等于5月22日EMA12: {state.ema12} vs {ema12_522[-1]}")
    print(f"  差异: {abs(state.ema12 - ema12_522[-1])}")


if __name__ == "__main__":
    from datetime import date
    check_ema()
