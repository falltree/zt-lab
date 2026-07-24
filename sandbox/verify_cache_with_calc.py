#!/usr/bin/env python3
"""
用状态缓存验证因子计算的正确性
1. 加载状态缓存（5月22日的状态）
2. 用缓存计算5月19和20日的因子
3. 对比计算结果和系统现有数据
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.factor_state import incremental_compute_symbol, FactorStateCache
from datetime import date


def verify_with_cache():
    """用缓存验证因子计算"""
    print(f"{'='*80}")
    print(f"用状态缓存验证因子计算的正确性")
    print(f"{'='*80}")

    freq = 'daily'
    cache_path = Path("/home/falltree/zt-lab/storage/meta/factor_state") / freq / "state.parquet"

    # 1. 加载状态缓存
    print(f"\n[1] 加载状态缓存...")
    if not cache_path.exists():
        print(f"❌ 缓存文件不存在")
        return False

    df_cache = pl.read_parquet(cache_path)
    print(f"✓ 缓存数据: {len(df_cache)} 只股票")

    # 2. 加载raw数据
    print(f"\n[2] 加载raw数据...")
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    for year, month in [(2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    df_raw = df_raw.sort(["symbol", "date"])
    print(f"✓ Raw数据: {len(df_raw)} 行")

    # 3. 加载因子数据（用于对比）
    print(f"\n[3] 加载因子数据...")
    factor_path = PathGuard.get_factor_path(freq)
    df_factor = pl.DataFrame()

    for year, month in [(2026, 5)]:
        p_path = Path(factor_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_factor = pl.concat([df_factor, df_part], rechunk=True)

    df_factor = df_factor.sort(["symbol", "date"])
    print(f"✓ 因子数据: {len(df_factor)} 行")

    # 4. 测试几只股票
    print(f"\n[4] 验证测试...")
    sample_symbols = ["000683", "600757", "000001"]

    all_passed = True
    for target_date in [date(2026, 5, 19), date(2026, 5, 20)]:
        print(f"\n  === 验证日期: {target_date} ===")

        for symbol in sample_symbols:
            # 获取缓存状态
            cache_row = df_cache.filter(pl.col("symbol") == symbol)
            if len(cache_row) == 0:
                print(f"    {symbol}: ❌ 无缓存")
                continue

            # 获取目标日期的raw数据
            target_raw = df_raw.filter(
                (pl.col("symbol") == symbol) &
                (pl.col("date") == target_date)
            )

            if len(target_raw) == 0:
                print(f"    {symbol}: ⚠️ {target_date}无raw数据")
                continue

            # 获取目标日期的因子数据（现有正确数据）
            target_factor = df_factor.filter(
                (pl.col("symbol") == symbol) &
                (pl.col("date") == target_date)
            )

            if len(target_factor) == 0:
                print(f"    {symbol}: ⚠️ {target_date}无因子数据")
                continue

            # 从缓存恢复状态
            cache = FactorStateCache(freq)
            cache.load()  # 先加载缓存
            state = cache.get_state(symbol)

            if state is None:
                print(f"    {symbol}: ❌ 无法恢复状态")
                all_passed = False
                continue

            # 用状态计算目标日期的因子
            df_computed = incremental_compute_symbol(symbol, state, target_raw)

            if len(df_computed) == 0:
                print(f"    {symbol}: ❌ 计算失败")
                all_passed = False
                continue

            # 对比因子值
            ignore_cols = {'symbol', 'date', 'datetime', 'year', 'month'}
            factor_cols = [c for c in target_factor.columns if c not in ignore_cols]

            diff_count = 0
            for col in sorted(factor_cols):
                v1 = target_factor[col].item()
                v2 = df_computed[col].item()

                if v1 is None or v2 is None:
                    continue

                abs_diff = abs(float(v1) - float(v2))
                if abs_diff > 1e-5:
                    diff_count += 1
                    pct = abs_diff / (abs(float(v1)) + 1e-10) * 100
                    print(f"      {col:20s}: 现有={float(v1):12.4f}, 计算={float(v2):12.4f}, 差异={abs_diff:.6f} ({pct:.2f}%)")

            if diff_count == 0:
                print(f"    {symbol}: ✅ 所有因子一致")
            else:
                print(f"    {symbol}: ❌ {diff_count}个因子不一致")
                all_passed = False

    print(f"\n{'='*80}")
    print(f"验证总结")
    print(f"{'='*80}")

    if all_passed:
        print(f"✅ 验证通过！状态缓存正确，增量计算结果与现有数据一致")
    else:
        print(f"❌ 验证失败！存在不一致")

    return all_passed


if __name__ == "__main__":
    success = verify_with_cache()
    sys.exit(0 if success else 1)
