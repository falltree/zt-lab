#!/usr/bin/env python3
"""
正确的增量更新测试 - 模拟真实update流程
1. 从已有因子数据读取warmup状态
2. 从raw数据读取新增数据
3. 验证递推计算结果是否正确
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.factor_state import incremental_compute_symbol, FactorStateCache, SymbolFactorState
from engines.factors.validated_factor_calculator import get_calculator
from datetime import date


def load_existing_factors(symbol, freq):
    """从已有因子分区加载warmup数据"""
    factor_path = PathGuard.get_factor_path(freq)
    df_factor = pl.DataFrame()

    # 加载4-5月的因子数据
    for year, month in [(2026, 4), (2026, 5)]:
        p_path = Path(factor_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_factor = pl.concat([df_factor, df_part], rechunk=True)

    return df_factor.sort("date")


def load_raw_data(symbol, freq):
    """从raw分区加载数据"""
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    for year, month in [(2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    return df_raw.sort("date")


def test_incremental_update_flow(symbol):
    """测试真实的增量更新流程"""
    print(f"\n{'='*80}")
    print(f"测试股票: {symbol}")
    print(f"{'='*80}")

    freq = 'daily'

    # 1. 加载已有因子数据（warmup基础）
    print(f"\n[1] 加载已有因子数据...")
    df_factors = load_existing_factors(symbol, freq)
    if len(df_factors) == 0:
        print(f"❌ 无因子数据")
        return False

    df_factors = df_factors.sort("date")
    last_factor_date = df_factors["date"].max()
    print(f"✓ 因子数据: {len(df_factors)} 行, 最新日期: {last_factor_date}")

    # 2. 加载raw数据
    print(f"\n[2] 加载raw数据...")
    df_raw = load_raw_data(symbol, freq)
    if len(df_raw) == 0:
        print(f"❌ 无raw数据")
        return False

    df_raw = df_raw.sort("date")
    last_raw_date = df_raw["date"].max()
    print(f"✓ Raw数据: {len(df_raw)} 行, 最新日期: {last_raw_date}")

    # 3. 从因子数据初始化状态
    print(f"\n[3] 从因子数据初始化状态...")
    warmup_dates = [d for d in df_factors["date"].to_list() if d <= date(2026, 5, 19)]
    warmup_factor = df_factors.filter(pl.col("date").is_in(warmup_dates))

    if len(warmup_factor) == 0:
        print(f"❌ 无warmup因子数据")
        return False

    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, warmup_factor)
    print(f"✓ 状态初始化完成，last_date={state.last_date}")

    # 4. 从raw数据提取新增数据
    print(f"\n[4] 提取新增数据...")
    new_dates = [d for d in df_raw["date"].to_list() if d > date(2026, 5, 19)]
    new_bars = df_raw.filter(pl.col("date").is_in(new_dates))

    if len(new_bars) == 0:
        print(f"❌ 无新增数据")
        return False

    print(f"✓ 新增数据: {len(new_bars)} 行, 日期范围: {new_dates[0]} ~ {new_dates[-1]}")

    # 5. 递推计算
    print(f"\n[5] 递推计算...")
    df_incremental = incremental_compute_symbol(symbol, state, new_bars)
    print(f"✓ 递推计算完成: {len(df_incremental)} 行")

    # 6. 全量计算（正确答案）
    print(f"\n[6] 全量计算（正确答案）...")
    calc = get_calculator()
    df_full = calc.compute_all_factors(df_raw)
    print(f"✓ 全量计算完成: {len(df_full)} 行")

    # 7. 对比
    print(f"\n[7] 对比结果...")
    target_dates = new_dates  # 对比所有新增日期

    all_passed = True
    for target_date in target_dates:
        print(f"\n  日期: {target_date}")

        df_full_target = df_full.filter(pl.col("date") == target_date)
        df_incr_target = df_incremental.filter(pl.col("date") == target_date)

        if len(df_full_target) == 0 or len(df_incr_target) == 0:
            print(f"    ⚠️ 无数据")
            continue

        ignore_cols = {'symbol', 'date', 'datetime', 'year', 'month'}
        factor_cols = [c for c in df_full.columns if c not in ignore_cols]

        diff_count = 0
        for col in sorted(factor_cols):
            v1 = df_full_target[col].item()
            v2 = df_incr_target[col].item()

            if v1 is None or v2 is None:
                continue

            abs_diff = abs(float(v1) - float(v2))
            if abs_diff > 1e-5:
                diff_count += 1
                pct = abs_diff / (abs(float(v1)) + 1e-10) * 100
                print(f"    {col:20s} ❌ 差异: {abs_diff:.6f} ({pct:.2f}%)")

        if diff_count == 0:
            print(f"    ✅ 所有因子一致")
        else:
            print(f"    ❌ {diff_count} 个因子不一致")
            all_passed = False

    return all_passed


def main():
    print(f"{'='*80}")
    print(f"真实的增量更新流程测试")
    print(f"{'='*80}")

    # 测试2只股票
    symbols = ["000683", "600757"]

    results = {}
    for symbol in symbols:
        results[symbol] = test_incremental_update_flow(symbol)

    print(f"\n{'='*80}")
    print(f"测试总结")
    print(f"{'='*80}")
    for symbol, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{symbol}: {status}")

    all_passed = all(results.values())
    if all_passed:
        print(f"\n🎉 所有测试通过!")
    else:
        print(f"\n⚠️ 有测试失败!")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
