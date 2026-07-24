#!/usr/bin/env python3
"""
调试增量计算
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from engines.factors.factor_state import FactorStateCache, SymbolFactorState, incremental_compute_symbol
from engines.factors.validated_factor_calculator import get_calculator
from datetime import date


def debug_incremental():
    """调试增量计算"""
    print(f"{'='*80}")
    print(f"调试增量计算")
    print(f"{'='*80}")

    symbol = "000683"
    freq = 'daily'

    # 1. 加载缓存状态
    print(f"\n[1] 加载缓存状态...")
    cache = FactorStateCache(freq)
    cache.load()
    state = cache.get_state(symbol)

    if state is None:
        print(f"❌ 无缓存状态")
        return

    print(f"✓ last_date: {state.last_date}")
    print(f"✓ bar_count: {state.bar_count}")
    print(f"✓ ema12: {state.ema12}")
    print(f"✓ ema26: {state.ema26}")
    print(f"✓ dea: {state.dea}")

    # 2. 加载完整的raw数据（和update时一样）
    print(f"\n[2] 加载完整raw数据...")
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    # 和update_engine一样，加载所有受影响的分区
    for year, month in [(2025, 4), (2025, 5), (2025, 6), (2025, 7), (2025, 8), (2025, 9),
                        (2025, 10), (2025, 11), (2025, 12),
                        (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    df_raw = df_raw.sort("date")
    print(f"✓ Raw数据: {len(df_raw)} 行")
    print(f"  日期范围: {df_raw['date'].min()} ~ {df_raw['date'].max()}")
    print(f"  最后5天: {df_raw.tail(5)['date'].to_list()}")

    # 3. 获取5月22日的数据
    raw_522 = df_raw.filter(pl.col("date") == date(2026, 5, 22))
    print(f"\n[3] 5月22日raw数据: {len(raw_522)} 行")

    # 4. 用全量计算获取5月22日的正确因子
    print(f"\n[4] 全量计算...")
    calc = get_calculator()
    df_full = calc.compute_all_factors(df_raw)
    df_full_522 = df_full.filter(pl.col("date") == date(2026, 5, 22))
    print(f"✓ 全量计算: {len(df_full)} 行")

    # 5. 用增量计算获取5月22日的因子
    print(f"\n[5] 增量计算...")
    df_incr = incremental_compute_symbol(symbol, state, raw_522)
    print(f"✓ 增量计算: {len(df_incr)} 行")

    # 6. 对比
    print(f"\n[6] 对比因子...")

    factor_cols = ['zl12', 'zl6', 'zl3', 'dif', 'dea', 'rsi1', 'k', 'd', 'j']

    for col in factor_cols:
        v1 = df_full_522[col].item()
        v2 = df_incr[col].item()

        if v1 is None or v2 is None:
            print(f"  {col:10s}: None")
            continue

        abs_diff = abs(float(v1) - float(v2))
        pct = abs_diff / (abs(float(v1)) + 1e-10) * 100

        if abs_diff > 1e-5:
            print(f"  {col:10s}: 全量={float(v1):12.4f}, 增量={float(v2):12.4f}, 差异={abs_diff:.6f} ({pct:.2f}%) ❌")
        else:
            print(f"  {col:10s}: 全量={float(v1):12.4f}, 增量={float(v2):12.4f}, 一致 ✅")


if __name__ == "__main__":
    debug_incremental()
