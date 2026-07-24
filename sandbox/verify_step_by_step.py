#!/usr/bin/env python3
"""
验证增量计算的正确性
测试：用init_from_warmup初始化 -> 增量计算5月20日 -> 检查结果
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from engines.factors.factor_state import FactorStateCache, incremental_compute_symbol
from engines.factors.validated_factor_calculator import get_calculator
from datetime import date


def verify_step_by_step():
    """逐步验证"""
    print(f"{'='*80}")
    print(f"逐步验证增量计算")
    print(f"{'='*80}")

    symbol = "000683"
    freq = 'daily'

    # 1. 加载warmup数据（到5月19日）
    print(f"\n[1] 加载warmup数据...")
    raw_path = PathGuard.get_raw_path(freq)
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
    print(f"✓ Warmup数据: {len(df_raw)} 行")
    print(f"  最后日期: {df_raw['date'].max()}")

    # 2. 加载完整数据（用于全量计算对比）
    print(f"\n[2] 加载完整数据...")
    df_raw_full = pl.DataFrame()
    for year, month in [(2025, 4), (2025, 5), (2025, 6), (2025, 7), (2025, 8), (2025, 9),
                        (2025, 10), (2025, 11), (2025, 12),
                        (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_raw_full = pl.concat([df_raw_full, df_part], rechunk=True)
    df_raw_full = df_raw_full.sort("date")
    print(f"✓ 完整数据: {len(df_raw_full)} 行")

    # 3. 用init_from_warmup初始化状态
    print(f"\n[3] 初始化状态...")
    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, df_raw)
    print(f"✓ last_date: {state.last_date}")
    print(f"✓ EMA12: {state.ema12}")
    print(f"✓ EMA26: {state.ema26}")
    print(f"✓ DEA: {state.dea}")

    # 4. 全量计算5月20-22日
    print(f"\n[4] 全量计算...")
    calc = get_calculator()
    df_full = calc.compute_all_factors(df_raw_full)
    print(f"✓ 全量因子: {len(df_full)} 行")

    # 4. 增量计算5月20日
    print(f"\n[4] 增量计算5月20日...")
    raw_520 = df_raw_full.filter(pl.col("date") == date(2026, 5, 20))
    df_incr_520 = incremental_compute_symbol(symbol, state, raw_520)
    print(f"✓ 增量dif: {df_incr_520['dif'].item()}")
    print(f"✓ 增量dea: {df_incr_520['dea'].item()}")

    # 5. 对比
    print(f"\n[5] 对比...")
    df_full_520 = df_full.filter(pl.col("date") == date(2026, 5, 20))
    dif_diff = abs(df_full_520['dif'].item() - df_incr_520['dif'].item())
    dea_diff = abs(df_full_520['dea'].item() - df_incr_520['dea'].item())
    print(f"  DIF差异: {dif_diff}")
    print(f"  DEA差异: {dea_diff}")

    if dif_diff < 1e-5 and dea_diff < 1e-5:
        print(f"\n✅ 5月20日增量计算正确！")
    else:
        print(f"\n❌ 5月20日增量计算错误！")

    # 6. 检查更新后的状态
    print(f"\n[6] 更新后的状态...")
    print(f"  EMA12: {state.ema12}")
    print(f"  EMA26: {state.ema26}")
    print(f"  DEA: {state.dea}")

    # 7. 增量计算5月21日
    print(f"\n[7] 增量计算5月21日...")
    raw_521 = df_raw_full.filter(pl.col("date") == date(2026, 5, 21))
    df_incr_521 = incremental_compute_symbol(symbol, state, raw_521)

    # 全量计算5月21日
    df_full_521 = df_full.filter(pl.col("date") == date(2026, 5, 21))
    print(f"  全量dif: {df_full_521['dif'].item()}")
    print(f"  增量dif: {df_incr_521['dif'].item()}")
    print(f"  全量dea: {df_full_521['dea'].item()}")
    print(f"  增量dea: {df_incr_521['dea'].item()}")

    dif_diff = abs(df_full_521['dif'].item() - df_incr_521['dif'].item())
    dea_diff = abs(df_full_521['dea'].item() - df_incr_521['dea'].item())
    print(f"  DIF差异: {dif_diff}")
    print(f"  DEA差异: {dea_diff}")

    if dif_diff < 1e-5 and dea_diff < 1e-5:
        print(f"\n✅ 5月21日增量计算正确！")
    else:
        print(f"\n❌ 5月21日增量计算错误！")

    # 8. 增量计算5月22日
    print(f"\n[8] 增量计算5月22日...")
    raw_522 = df_raw_full.filter(pl.col("date") == date(2026, 5, 22))
    df_incr_522 = incremental_compute_symbol(symbol, state, raw_522)

    # 全量计算5月22日
    df_full_522 = df_full.filter(pl.col("date") == date(2026, 5, 22))
    print(f"  全量dif: {df_full_522['dif'].item()}")
    print(f"  增量dif: {df_incr_522['dif'].item()}")
    print(f"  全量dea: {df_full_522['dea'].item()}")
    print(f"  增量dea: {df_incr_522['dea'].item()}")

    dif_diff = abs(df_full_522['dif'].item() - df_incr_522['dif'].item())
    dea_diff = abs(df_full_522['dea'].item() - df_incr_522['dea'].item())
    print(f"  DIF差异: {dif_diff}")
    print(f"  DEA差异: {dea_diff}")

    if dif_diff < 1e-5 and dea_diff < 1e-5:
        print(f"\n✅ 5月22日增量计算正确！")
    else:
        print(f"\n❌ 5月22日增量计算错误！")


if __name__ == "__main__":
    verify_step_by_step()
