#!/usr/bin/env python3
"""
验证缓存状态中的中间值是否正确
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from engines.factors.factor_state import FactorStateCache, SymbolFactorState
from engines.factors.validated_factor_calculator import get_calculator
from datetime import date


def verify_state_values():
    """验证缓存状态中的中间值"""
    print(f"{'='*80}")
    print(f"验证缓存状态中的中间值")
    print(f"{'='*80}")

    symbol = "000683"
    freq = 'daily'

    # 1. 加载缓存状态
    print(f"\n[1] 加载缓存状态...")
    cache = FactorStateCache(freq)
    cache.load()
    state = cache.get_state(symbol)

    print(f"✓ last_date: {state.last_date}")
    print(f"✓ bar_count: {state.bar_count}")
    print(f"  EMA12: {state.ema12}")
    print(f"  EMA26: {state.ema26}")
    print(f"  DEA: {state.dea}")

    # 2. 用全量计算获取所有因子
    print(f"\n[2] 全量计算...")
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    for year, month in [(2025, 4), (2025, 5), (2025, 6), (2025, 7), (2025, 8), (2025, 9),
                        (2025, 10), (2025, 11), (2025, 12),
                        (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    calc = get_calculator()
    df_full = calc.compute_all_factors(df_raw)

    # 3. 获取缓存last_date前一天的数据
    # 缓存last_date是5月22日，所以检查5月21日的因子值
    last_date = state.last_date
    prev_date = date(2026, 5, 21)

    print(f"\n[3] 检查5月21日的因子值...")
    df_prev = df_full.filter(pl.col("date") == prev_date)

    if len(df_prev) == 0:
        print(f"❌ 5月21日无数据")
        return

    # 获取EMA12, EMA26, DEA的内部值（不是输出因子）
    # 需要从中间计算获取

    # 4. 手动计算EMA12, EMA26, DEA
    print(f"\n[4] 手动计算EMA12, EMA26, DEA...")

    df_for_calc = df_raw.filter(pl.col("date") <= prev_date)
    close_arr = df_for_calc["close"].to_numpy()

    # EMA12
    alpha12 = 2.0 / (12 + 1)
    ema12 = close_arr[0]
    for i in range(1, len(close_arr)):
        ema12 = alpha12 * close_arr[i] + (1 - alpha12) * ema12

    # EMA26
    alpha26 = 2.0 / (26 + 1)
    ema26 = close_arr[0]
    for i in range(1, len(close_arr)):
        ema26 = alpha26 * close_arr[i] + (1 - alpha26) * ema26

    # DIF
    dif = ema12 - ema26

    # DEA
    alpha9 = 2.0 / (9 + 1)
    dif_series = np.zeros(len(close_arr))

    # 重新计算每日的DIF
    ema12_series = np.zeros(len(close_arr))
    ema26_series = np.zeros(len(close_arr))
    ema12_val = close_arr[0]
    ema26_val = close_arr[0]

    for i in range(len(close_arr)):
        if i == 0:
            ema12_series[i] = close_arr[i]
            ema26_series[i] = close_arr[i]
        else:
            ema12_val = alpha12 * close_arr[i] + (1 - alpha12) * ema12_val
            ema26_val = alpha26 * close_arr[i] + (1 - alpha26) * ema26_val
            ema12_series[i] = ema12_val
            ema26_series[i] = ema26_val
        dif_series[i] = ema12_series[i] - ema26_series[i]

    # DEA是DIF的EMA9
    dea_val = dif_series[0]
    for i in range(1, len(dif_series)):
        dea_val = alpha9 * dif_series[i] + (1 - alpha9) * dea_val

    print(f"  5月21日最后收盘价: {close_arr[-1]}")
    print(f"  计算的EMA12: {ema12}")
    print(f"  计算的EMA26: {ema26}")
    print(f"  计算的DIF: {dif}")
    print(f"  计算的DEA: {dea_val}")

    # 5. 对比
    print(f"\n[5] 对比...")
    print(f"  缓存EMA12: {state.ema12}")
    print(f"  缓存EMA26: {state.ema26}")
    print(f"  缓存DEA: {state.dea}")

    ema12_diff = abs(state.ema12 - ema12)
    ema26_diff = abs(state.ema26 - ema26)
    dea_diff = abs(state.dea - dea_val)

    print(f"\n  EMA12差异: {ema12_diff}")
    print(f"  EMA26差异: {ema26_diff}")
    print(f"  DEA差异: {dea_diff}")

    if ema12_diff < 1e-6 and ema26_diff < 1e-6 and dea_diff < 1e-6:
        print(f"\n✅ 缓存状态正确！")
    else:
        print(f"\n❌ 缓存状态错误！")


if __name__ == "__main__":
    verify_state_values()
