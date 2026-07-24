#!/usr/bin/env python3
"""
最小化测试 - 只测试1-2只股票的增量计算逻辑
验证最新版本的update_engine是否正确！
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


def test_single_stock(symbol):
    """测试单只股票的增量计算"""
    print(f"\n{'='*80}")
    print(f"测试股票: {symbol}")
    print(f"{'='*80}")

    freq = 'daily'
    target_date = date(2026, 5, 20)

    # 1. 加载raw数据
    raw_path = PathGuard.get_raw_path(freq)
    df_raw = pl.DataFrame()

    for year, month in [(2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    if len(df_raw) == 0:
        print(f"❌ 无raw数据")
        return False

    df_raw = df_raw.sort("date")
    print(f"✓ 加载raw数据: {len(df_raw)} 行")

    # 2. 全量计算（正确结果）
    print(f"\n--- 全量计算 ---")
    calc = get_calculator()
    df_full = calc.compute_all_factors(df_raw)
    df_full_target = df_full.filter(pl.col('date') == target_date)

    if len(df_full_target) == 0:
        print(f"❌ 全量计算无目标日期数据")
        return False

    print(f"✓ 全量计算: {len(df_full)} 行，目标日期: {target_date}")

    # 3. 递推计算
    print(f"\n--- 递推计算 ---")
    warmup_df = df_raw.filter(pl.col('date') <= date(2026, 5, 19))
    new_bars = df_raw.filter(pl.col('date') >= date(2026, 5, 20))

    print(f"warmup数据: {len(warmup_df)} 行")
    print(f"新增数据: {len(new_bars)} 行")

    # 初始化状态
    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, warmup_df)
    print(f"✓ 状态初始化完成")

    # 递推计算
    df_incremental = incremental_compute_symbol(symbol, state, new_bars)
    df_incremental_target = df_incremental.filter(pl.col('date') == target_date)
    print(f"✓ 递推计算完成")

    # 4. 对比结果
    print(f"\n--- 对比结果 ---")
    ignore_cols = {'symbol', 'date', 'datetime', 'year', 'month'}
    factor_cols = [c for c in df_full.columns if c not in ignore_cols]

    diff_count = 0
    for col in sorted(factor_cols):
        v1 = df_full_target[col].item()
        v2 = df_incremental_target[col].item()

        if v1 is None or v2 is None:
            print(f"{col:20s} ⚠️  None值: 全量={v1}, 递推={v2}")
            continue

        abs_diff = abs(float(v1) - float(v2))
        if abs_diff > 1e-5:
            diff_count += 1
            pct = abs_diff / (abs(float(v1)) + 1e-10) * 100
            print(f"{col:20s} ❌ 差异: {abs_diff:.6f} ({pct:.2f}%)")
        else:
            print(f"{col:20s} ✓ 一致")

    print(f"\n总计: {len(factor_cols)} 个因子, {diff_count} 个差异")

    if diff_count == 0:
        print(f"✅ 测试通过!")
        return True
    else:
        print(f"❌ 测试失败! {diff_count} 个因子不一致")
        return False


def main():
    print(f"{'='*80}")
    print(f"增量更新逻辑测试 - 最小化版本")
    print(f"{'='*80}")

    # 只测试2只股票
    symbols = ["000683", "600757"]

    results = {}
    for symbol in symbols:
        results[symbol] = test_single_stock(symbol)

    print(f"\n{'='*80}")
    print(f"测试总结")
    print(f"{'='*80}")
    for symbol, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{symbol}: {status}")

    all_passed = all(results.values())
    if all_passed:
        print(f"\n🎉 所有测试通过! 可以执行完整的update命令")
        return 0
    else:
        print(f"\n⚠️ 有测试失败，请检查代码")
        return 1


if __name__ == "__main__":
    sys.exit(main())
