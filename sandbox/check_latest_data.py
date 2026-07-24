#!/usr/bin/env python3
"""
检查当前5月22日的因子数据是否正确
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator
from datetime import date


def check_latest_date():
    """检查5月22日的因子数据"""
    print(f"\n{'='*80}")
    print(f"检查当前5月22日的因子数据")
    print(f"{'='*80}")

    # 1. 加载因子数据（当前磁盘上的）
    factor_path = PathGuard.get_factor_path('daily')
    p_path = Path(factor_path) / "year=2026" / "month=05" / "data.parquet"

    if not p_path.exists():
        print(f"❌ 5月因子文件不存在")
        return

    df_factor = pl.read_parquet(p_path)
    print(f"✓ 加载因子数据: {len(df_factor)} 行")

    # 2. 检查000683和600757的5月22日数据
    symbols = ["000683", "600757"]
    target_date = date(2026, 5, 22)

    for symbol in symbols:
        print(f"\n--- 股票 {symbol} ---")
        df_sym = df_factor.filter(
            (pl.col("symbol") == symbol) &
            (pl.col("date") == target_date)
        )

        if len(df_sym) == 0:
            print(f"❌ 无5月22日数据")
            continue

        print(f"✓ 当前5月22日数据:")
        for col in ["adtm", "adx", "band_width", "rsi1", "k", "d", "zl1", "zl12"]:
            val = df_sym[col].item()
            print(f"  {col:12s}: {val}")

    # 3. 全量计算验证
    print(f"\n{'='*80}")
    print(f"全量计算验证")
    print(f"{'='*80}")

    # 加载raw数据
    raw_path = PathGuard.get_raw_path('daily')
    df_raw = pl.DataFrame()

    for year, month in [(2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol").is_in(symbols))
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    if len(df_raw) == 0:
        print(f"❌ 无raw数据")
        return

    df_raw = df_raw.sort(["symbol", "date"])

    # 全量计算
    calc = get_calculator()
    df_full = calc.compute_all_factors(df_raw)

    # 对比5月22日的数据
    print(f"\n对比5月22日因子数据:")
    for symbol in symbols:
        print(f"\n--- 股票 {symbol} ---")

        df_full_target = df_full.filter(
            (pl.col("symbol") == symbol) &
            (pl.col("date") == target_date)
        )

        df_factor_target = df_factor.filter(
            (pl.col("symbol") == symbol) &
            (pl.col("date") == target_date)
        )

        if len(df_full_target) == 0 or len(df_factor_target) == 0:
            print(f"  ⚠️ 缺少数据")
            continue

        diff_count = 0
        for col in ["adtm", "adx", "band_width", "rsi1", "k", "d", "zl1", "zl12"]:
            v1 = df_full_target[col].item()
            v2 = df_factor_target[col].item()

            if v1 is None or v2 is None:
                print(f"  {col:12s}: ⚠️ None")
                continue

            abs_diff = abs(float(v1) - float(v2))
            if abs_diff > 1e-5:
                diff_count += 1
                pct = abs_diff / (abs(float(v1)) + 1e-10) * 100
                print(f"  {col:12s}: ❌ 磁盘={v2:.4f}, 全量={v1:.4f}, 差异={abs_diff:.6f} ({pct:.2f}%)")
            else:
                print(f"  {col:12s}: ✓ 一致")

        if diff_count == 0:
            print(f"  ✅ 所有因子一致")
        else:
            print(f"  ❌ {diff_count} 个因子不一致")


if __name__ == "__main__":
    check_latest_date()
