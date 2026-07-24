#!/usr/bin/env python3
"""
正确的增量更新测试
关键：init_from_warmup需要raw数据(OHLCV)，不能用因子数据！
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

    # 1. 加载raw数据
    print(f"\n[1] 加载raw数据...")
    df_raw = load_raw_data(symbol, freq)
    if len(df_raw) == 0:
        print(f"❌ 无raw数据")
        return False

    df_raw = df_raw.sort("date")
    print(f"✓ Raw数据: {len(df_raw)} 行, 日期范围: {df_raw['date'].min()} ~ {df_raw['date'].max()}")

    # 2. 分割warmup和新增数据
    # warmup: 到5月19日（用于初始化状态）
    # 新增: 5月20日起（用于递推计算）
    warmup_df = df_raw.filter(pl.col("date") <= date(2026, 5, 19))
    new_bars = df_raw.filter(pl.col("date") >= date(2026, 5, 20))

    if len(warmup_df) == 0 or len(new_bars) == 0:
        print(f"❌ 数据不足")
        return False

    print(f"✓ Warmup数据: {len(warmup_df)} 行 (到 {warmup_df['date'].max()})")
    print(f"✓ 新增数据: {len(new_bars)} 行 ({new_bars['date'].min()} ~ {new_bars['date'].max()})")

    # 3. 从warmup raw数据初始化状态
    print(f"\n[2] 从warmup raw数据初始化状态...")
    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, warmup_df)
    print(f"✓ 状态初始化完成, last_date={state.last_date}")

    # 4. 递推计算新增数据
    print(f"\n[3] 递推计算新增数据...")
    df_incremental = incremental_compute_symbol(symbol, state, new_bars)
    print(f"✓ 递推计算完成: {len(df_incremental)} 行")

    # 5. 全量计算（正确答案）
    print(f"\n[4] 全量计算（正确答案）...")
    calc = get_calculator()
    df_full = calc.compute_all_factors(df_raw)
    print(f"✓ 全量计算完成: {len(df_full)} 行")

    # 6. 对比每个新增日期
    print(f"\n[5] 对比结果...")
    target_dates = new_bars["date"].to_list()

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
    print(f"真实的增量更新流程测试 (v2)")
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
        print(f"\n🎉 所有测试通过! update_engine逻辑正确")
    else:
        print(f"\n⚠️ 有测试失败! update_engine逻辑有问题")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
