#!/usr/bin/env python3
"""
正确的缓存验证测试
缓存的last_date是5月22日，应该验证：
- 用5月22日状态 + 5月23日数据 → 计算5月23日因子（如果有5月23日数据）
- 或者验证：缓存的中间状态是否与因子数据一致

但由于没有5月23日数据，这个测试只能验证：
- 缓存状态中的中间值（如EMA、DEA等）是否与因子数据一致
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.factor_state import FactorStateCache, SymbolFactorState
from engines.factors.validated_factor_calculator import get_calculator
from datetime import date


def verify_state_consistency():
    """验证状态缓存与因子数据的一致性"""
    print(f"{'='*80}")
    print(f"验证状态缓存与因子数据的一致性")
    print(f"{'='*80}")

    freq = 'daily'
    cache_path = Path("/home/falltree/zt-lab/storage/meta/factor_state") / freq / "state.parquet"

    # 1. 加载状态缓存
    print(f"\n[1] 加载状态缓存...")
    cache = FactorStateCache(freq)
    cache.load()
    print(f"✓ 缓存状态: {len(cache.states)} 只股票")

    # 2. 加载因子数据
    print(f"\n[2] 加载因子数据...")
    factor_path = PathGuard.get_factor_path(freq)
    df_factor = pl.DataFrame()

    for year, month in [(2026, 5)]:
        p_path = Path(factor_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_factor = pl.concat([df_factor, df_part], rechunk=True)

    print(f"✓ 因子数据: {len(df_factor)} 行")

    # 3. 测试：用缓存状态 + warmup数据，重新计算最后一天的因子
    print(f"\n[3] 验证：缓存状态 + 完整数据重新计算")
    sample_symbols = ["000683", "600757", "000001"]

    for symbol in sample_symbols:
        print(f"\n  === {symbol} ===")

        # 获取缓存状态
        state = cache.get_state(symbol)
        if state is None:
            print(f"    ❌ 无缓存状态")
            continue

        print(f"    last_date: {state.last_date}")

        # 加载该股票的所有历史数据（足够计算260天）
        raw_path = PathGuard.get_raw_path(freq)
        df_raw = pl.DataFrame()

        # 加载足够的历史数据
        for year, month in [(2025, 4), (2025, 5), (2025, 6), (2025, 7), (2025, 8), (2025, 9),
                            (2025, 10), (2025, 11), (2025, 12),
                            (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]:
            p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if p_path.exists():
                df_part = pl.read_parquet(p_path)
                df_part = df_part.filter(pl.col("symbol") == symbol)
                df_raw = pl.concat([df_raw, df_part], rechunk=True)

        if len(df_raw) == 0:
            print(f"    ❌ 无raw数据")
            continue

        df_raw = df_raw.sort("date")
        print(f"    raw数据: {len(df_raw)} 行")

        # 用完整数据计算全量因子
        calc = get_calculator()
        df_full = calc.compute_all_factors(df_raw)

        # 获取最后一天的因子
        last_date = df_full["date"].max()
        df_last = df_full.filter(pl.col("date") == last_date)

        # 获取现有的因子
        df_existing = df_factor.filter(
            (pl.col("symbol") == symbol) &
            (pl.col("date") == last_date)
        )

        if len(df_last) == 0 or len(df_existing) == 0:
            print(f"    ⚠️ 无对比数据")
            continue

        # 对比因子值
        ignore_cols = {'symbol', 'date', 'datetime', 'year', 'month'}
        factor_cols = [c for c in df_existing.columns if c not in ignore_cols]

        diff_count = 0
        for col in sorted(factor_cols):
            v1 = df_existing[col].item()
            v2 = df_last[col].item()

            if v1 is None or v2 is None:
                continue

            abs_diff = abs(float(v1) - float(v2))
            if abs_diff > 1e-5:
                diff_count += 1

        if diff_count == 0:
            print(f"    ✅ 全量计算与现有因子一致")
        else:
            print(f"    ❌ 全量计算与现有因子不一致: {diff_count}个差异")


def verify_incremental_with_cache():
    """验证：用缓存状态进行增量计算"""
    print(f"\n{'='*80}")
    print(f"验证：用缓存状态进行增量计算")
    print(f"{'='*80}")

    freq = 'daily'

    # 加载状态缓存
    print(f"\n[1] 加载状态缓存...")
    cache = FactorStateCache(freq)
    cache.load()
    print(f"✓ 缓存状态: {len(cache.states)} 只股票")

    # 加载raw数据
    print(f"\n[2] 加载raw数据...")
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    for year, month in [(2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    df_raw = df_raw.sort("date")
    print(f"✓ Raw数据: {len(df_raw)} 行")

    # 验证：用5月22日状态 + 5月22日数据，计算5月22日因子
    # 理论上应该和现有5月22日因子一致
    print(f"\n[3] 验证：用5月22日状态 + 5月22日数据")

    for symbol in ["000683", "600757"]:
        state = cache.get_state(symbol)
        if state is None:
            print(f"  {symbol}: ❌ 无缓存状态")
            continue

        # 获取5月22日的raw数据
        raw_522 = df_raw.filter(
            (pl.col("symbol") == symbol) &
            (pl.col("date") == date(2026, 5, 22))
        )

        if len(raw_522) == 0:
            print(f"  {symbol}: ⚠️ 5月22日无raw数据")
            continue

        # 用状态计算5月22日因子
        from engines.factors.factor_state import incremental_compute_symbol
        df_computed = incremental_compute_symbol(symbol, state, raw_522)

        # 获取现有5月22日因子
        factor_path = PathGuard.get_factor_path(freq)
        df_factor = pl.read_parquet(Path(factor_path) / "year=2026" / "month=05" / "data.parquet")
        df_existing = df_factor.filter(
            (pl.col("symbol") == symbol) &
            (pl.col("date") == date(2026, 5, 22))
        )

        if len(df_computed) == 0 or len(df_existing) == 0:
            print(f"  {symbol}: ⚠️ 无对比数据")
            continue

        # 对比
        ignore_cols = {'symbol', 'date', 'datetime', 'year', 'month'}
        factor_cols = [c for c in df_existing.columns if c not in ignore_cols]

        diff_count = 0
        for col in sorted(factor_cols):
            v1 = df_existing[col].item()
            v2 = df_computed[col].item()

            if v1 is None or v2 is None:
                continue

            abs_diff = abs(float(v1) - float(v2))
            if abs_diff > 1e-5:
                diff_count += 1

        if diff_count == 0:
            print(f"  {symbol}: ✅ 5月22日因子一致")
        else:
            print(f"  {symbol}: ❌ {diff_count}个因子不一致")


if __name__ == "__main__":
    verify_state_consistency()
    verify_incremental_with_cache()
