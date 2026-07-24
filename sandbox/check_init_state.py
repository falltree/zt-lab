#!/usr/bin/env python3
"""
检查init_from_warmup返回的state
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.factor_state import FactorStateCache
from datetime import date


def check_init_state():
    """检查init_from_warmup返回的state"""
    print(f"{'='*80}")
    print(f"检查init_from_warmup返回的state")
    print(f"{'='*80}")

    symbol = "000683"
    freq = 'daily'

    # 1. 加载warmup数据（和update时一样）
    print(f"\n[1] 加载warmup数据...")
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    # 加载到5月19日为止的数据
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
    print(f"✓ Warmup数据: {len(df_raw)} 行")
    print(f"  日期范围: {df_raw['date'].min()} ~ {df_raw['date'].max()}")

    # 2. 用init_from_warmup初始化状态
    print(f"\n[2] 初始化状态...")
    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, df_raw)

    print(f"✓ last_date: {state.last_date}")
    print(f"✓ bar_count: {state.bar_count}")
    print(f"  EMA12: {state.ema12}")
    print(f"  EMA26: {state.ema26}")
    print(f"  DEA: {state.dea}")

    # 3. 检查warmup最后一天的因子值
    print(f"\n[3] 检查warmup最后一天的因子值...")
    from engines.factors.validated_factor_calculator import get_calculator
    calc = get_calculator()
    df_factor = calc.compute_all_factors(df_raw)

    last_row = df_factor.tail(1)
    print(f"  最后日期: {last_row['date'].item()}")
    print(f"  最后收盘价: {last_row['close'].item()}")
    print(f"  dif因子: {last_row['dif'].item()}")
    print(f"  dea因子: {last_row['dea'].item()}")

    # 4. 手动计算EMA12, EMA26
    print(f"\n[4] 手动计算EMA12, EMA26...")
    close_arr = df_raw["close"].to_numpy()

    alpha12 = 2.0 / (12 + 1)
    alpha26 = 2.0 / (26 + 1)

    ema12 = close_arr[0]
    ema26 = close_arr[0]
    for i in range(1, len(close_arr)):
        ema12 = alpha12 * close_arr[i] + (1 - alpha12) * ema12
        ema26 = alpha26 * close_arr[i] + (1 - alpha26) * ema26

    dif = ema12 - ema26

    print(f"  计算EMA12: {ema12}")
    print(f"  计算EMA26: {ema26}")
    print(f"  计算DIF: {dif}")

    # 5. 对比
    print(f"\n[5] 对比...")
    print(f"  init返回EMA12: {state.ema12}")
    print(f"  手动计算EMA12: {ema12}")
    print(f"  差异: {abs(state.ema12 - ema12)}")

    print(f"\n  init返回DEA: {state.dea}")
    print(f"  dif因子: {last_row['dea'].item()}")
    print(f"  差异: {abs(state.dea - last_row['dea'].item())}")


if __name__ == "__main__":
    check_init_state()
