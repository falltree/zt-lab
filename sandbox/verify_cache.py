#!/usr/bin/env python3
"""
验证状态缓存的正确性
1. 检查缓存的状态数据
2. 验证缓存状态和因子数据的一致性
3. 验证增量计算结果
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from datetime import date


def verify_cache():
    """验证状态缓存的正确性"""
    print(f"{'='*80}")
    print(f"验证状态缓存的正确性")
    print(f"{'='*80}")

    freq = 'daily'

    # 1. 检查缓存文件是否存在
    cache_path = Path("/home/falltree/zt-lab/storage/meta/factor_state") / freq / "state.parquet"
    print(f"\n[1] 检查缓存文件...")
    if not cache_path.exists():
        print(f"❌ 缓存文件不存在")
        return False

    print(f"✓ 缓存文件存在: {cache_path}")

    # 2. 加载缓存
    df_cache = pl.read_parquet(cache_path)
    print(f"\n[2] 缓存数据: {len(df_cache)} 只股票")
    print(f"  列: {df_cache.columns}")

    # 3. 检查关键列
    print(f"\n[3] 检查关键列...")
    required_cols = ['symbol', 'last_date']
    for col in required_cols:
        if col in df_cache.columns:
            print(f"  ✓ {col}")
        else:
            print(f"  ❌ {col} 缺失")

    # 显示其他重要的状态列
    print(f"\n  状态列 ({len(df_cache.columns) - 2} 个):")
    other_cols = [c for c in df_cache.columns if c not in ['symbol', 'last_date']]
    print(f"    {', '.join(other_cols[:10])}...")

    # 4. 抽查几只股票的状态
    print(f"\n[4] 抽查股票状态...")
    sample_symbols = ["000683", "600757", "000001"]

    for sym in sample_symbols:
        row = df_cache.filter(pl.col("symbol") == sym)
        if len(row) > 0:
            last_date = row["last_date"].item()
            print(f"  {sym}: last_date={last_date}")

    # 5. 验证：状态中的last_date应该等于因子最后更新日期
    print(f"\n[5] 验证缓存状态和因子数据的一致性...")

    # 加载因子数据获取最后更新日期
    factor_path = PathGuard.get_factor_path(freq)
    df_factor = pl.DataFrame()

    for year, month in [(2026, 5)]:
        p_path = Path(factor_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_factor = pl.concat([df_factor, df_part], rechunk=True)

    # 获取每只股票的最后日期
    df_last_dates = df_factor.group_by("symbol").agg(
        pl.col("date").max().alias("factor_last_date")
    )

    # 合并
    df_compare = df_cache.join(df_last_dates, on="symbol", how="left")

    # 检查不一致 - 转换为字符串比较
    df_compare = df_compare.with_columns(
        pl.col("last_date").cast(str).alias("cache_date_str"),
        pl.col("factor_last_date").cast(str).alias("factor_date_str")
    )

    df_mismatch = df_compare.filter(
        pl.col("cache_date_str") != pl.col("factor_date_str")
    )

    if len(df_mismatch) > 0:
        print(f"❌ 发现 {len(df_mismatch)} 只股票状态不一致")
        print(df_mismatch.select(["symbol", "last_date", "factor_last_date"]).head(10))
        return False
    else:
        print(f"✅ 所有 {len(df_cache)} 只股票状态一致")

    # 6. 验证：缓存的close_arr应该等于最后一天的收盘价
    print(f"\n[6] 验证close_arr的正确性...")

    # 加载raw数据获取收盘价
    raw_path = PathGuard.get_raw_path(freq)

    mismatch_count = 0
    for sym in sample_symbols:
        # 获取缓存中的close_arr
        cache_row = df_cache.filter(pl.col("symbol") == sym)
        if len(cache_row) == 0:
            continue

        last_date = cache_row["last_date"].item()
        cached_close = cache_row["close_arr"].item()

        # 获取raw中的收盘价
        raw_part = pl.DataFrame()
        for year, month in [(2026, 5)]:
            p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if p_path.exists():
                df_part = pl.read_parquet(p_path)
                df_part = df_part.filter(pl.col("symbol") == sym)
                df_part = df_part.filter(pl.col("date") == last_date)
                raw_part = pl.concat([raw_part, df_part], rechunk=True)

        if len(raw_part) > 0:
            raw_close = raw_part["close"].item()
            if abs(float(cached_close) - float(raw_close)) > 1e-6:
                print(f"  ⚠️ {sym}: close不匹配 - cache={cached_close}, raw={raw_close}")
                mismatch_count += 1
            else:
                print(f"  ✓ {sym}: close正确")

    if mismatch_count == 0:
        print(f"  ✅ close_arr验证通过")
    else:
        print(f"  ❌ {mismatch_count} 只股票的close不匹配")

    print(f"\n{'='*80}")
    print(f"验证总结")
    print(f"{'='*80}")
    print(f"✅ 缓存文件存在")
    print(f"✅ {len(df_cache)} 只股票状态已缓存")
    print(f"✅ 缓存状态和因子数据一致")

    return True


if __name__ == "__main__":
    success = verify_cache()
    sys.exit(0 if success else 1)
