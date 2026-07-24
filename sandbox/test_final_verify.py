#!/usr/bin/env python3
"""
最终验证测试 - 用完整的warmup数据（260交易日）
阈值：允许0.01%以内的浮点精度差异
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


def load_raw_data_full(symbol, freq):
    """从raw分区加载足够的历史数据"""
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

    return df_raw.sort("date")


def load_existing_factor(symbol, target_date, freq):
    """加载现有的因子数据"""
    factor_path = PathGuard.get_factor_path(freq)
    df_factor = pl.DataFrame()

    p_path = Path(factor_path) / f"year={target_date.year}" / f"month={target_date.month:02d}" / "data.parquet"
    if p_path.exists():
        df_part = pl.read_parquet(p_path)
        df_part = df_part.filter(pl.col("symbol") == symbol)
        df_part = df_part.filter(pl.col("date") == target_date)
        df_factor = df_part

    return df_factor


def test_verify_519_full(symbol, threshold=0.01):
    """用完整的warmup数据验证5月19日的计算"""
    print(f"\n{'='*80}")
    print(f"验证股票: {symbol} (阈值: {threshold}%)")
    print(f"{'='*80}")

    freq = 'daily'
    target_date = date(2026, 5, 19)

    # 1. 加载现有5月19日的正确数据
    print(f"\n[1] 加载现有的5月19日正确数据...")
    df_existing = load_existing_factor(symbol, target_date, freq)

    if len(df_existing) == 0:
        print(f"❌ 现有5月19日数据不存在")
        return False

    print(f"✓ 现有5月19日数据: {len(df_existing)} 行")

    # 2. 加载完整的raw数据
    print(f"\n[2] 加载完整的raw数据...")
    df_raw = load_raw_data_full(symbol, freq)
    if len(df_raw) == 0:
        print(f"❌ 无raw数据")
        return False

    print(f"✓ Raw数据: {len(df_raw)} 行")
    print(f"✓ 日期范围: {df_raw['date'].min()} ~ {df_raw['date'].max()}")

    # 3. 分割warmup和目标数据
    warmup_df = df_raw.filter(pl.col("date") < target_date)
    target_bar = df_raw.filter(pl.col("date") == target_date)

    if len(warmup_df) == 0 or len(target_bar) == 0:
        print(f"❌ 数据不足")
        return False

    print(f"✓ Warmup数据: {len(warmup_df)} 行 (到 {warmup_df['date'].max()})")
    print(f"✓ 目标数据: {len(target_bar)} 行 ({target_bar['date'].min()})")

    # 4. 从warmup数据初始化状态
    print(f"\n[3] 从warmup数据初始化状态...")
    cache = FactorStateCache(freq)
    state = cache.init_from_warmup(symbol, warmup_df)
    print(f"✓ 状态初始化完成, last_date={state.last_date}")

    # 5. 递推计算5月19日
    print(f"\n[4] 递推计算5月19日...")
    df_computed = incremental_compute_symbol(symbol, state, target_bar)
    print(f"✓ 递推计算完成: {len(df_computed)} 行")

    # 6. 对比
    print(f"\n[5] 对比结果...")

    ignore_cols = {'symbol', 'date', 'datetime', 'year', 'month'}
    factor_cols = [c for c in df_existing.columns if c not in ignore_cols]

    diff_count = 0
    for col in sorted(factor_cols):
        v1 = df_existing[col].item()
        v2 = df_computed[col].item()

        if v1 is None or v2 is None:
            print(f"{col:20s} ⚠️  None值: 现有={v1}, 计算={v2}")
            continue

        abs_diff = abs(float(v1) - float(v2))
        pct = abs_diff / (abs(float(v1)) + 1e-10) * 100

        if pct > threshold:
            diff_count += 1
            print(f"{col:20s} ❌ 差异: {abs_diff:.6f} ({pct:.4f}%)")
        else:
            print(f"{col:20s} ✓ 一致 ({pct:.4f}%)")

    print(f"\n总计: {len(factor_cols)} 个因子, {diff_count} 个超过{threshold}%的差异")

    if diff_count == 0:
        print(f"✅ 验证通过! 递推计算与现有数据一致")
        return True
    else:
        print(f"❌ 验证失败! {diff_count} 个因子超过阈值")
        return False


def main():
    print(f"{'='*80}")
    print(f"最终验证测试 - 用260交易日warmup验证5月19日")
    print(f"{'='*80}")

    symbols = ["000683", "600757"]

    results = {}
    for symbol in symbols:
        results[symbol] = test_verify_519_full(symbol)

    print(f"\n{'='*80}")
    print(f"验证总结")
    print(f"{'='*80}")
    for symbol, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{symbol}: {status}")

    all_passed = all(results.values())
    if all_passed:
        print(f"\n🎉 所有验证通过! update_engine逻辑正确")
        print(f"   可以执行: dh update daily")
    else:
        print(f"\n⚠️ 有验证失败! 需要修复后重新测试")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
