#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试：是否可以直接用目标日期的数据计算因子？
还是必须计算所有warmup日期的因子？
"""
import sys
from pathlib import Path
import numpy as np

# 把项目根目录加入到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from datetime import date
import polars as pl
from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator

def test_dmi_with_target_dates():
    print("=" * 80)
    print(" 测试：是否可以直接用目标日期的数据计算因子？")
    print("=" * 80)

    symbol = '603391'
    freq = 'min60'

    # 方案A：加载所有warmup数据
    print("\n📊 方案A：加载260天warmup数据，计算所有日期的因子")
    from engines.incremental.update_engine import get_all_affected_dates
    all_dates = get_all_affected_dates([date(2026, 5, 21), date(2026, 5, 22)], 260, freq)
    print(f"   加载 {len(all_dates)} 天数据")

    raw_path = PathGuard.get_raw_path(freq)
    time_col = "datetime"

    # 加载数据
    all_df = []
    for d in all_dates:
        p = Path(raw_path) / f"year={d.year}" / f"month={d.month:02d}" / "data.parquet"
        if p.exists():
            df = pl.scan_parquet(p)
            df = df.filter(pl.col("symbol") == symbol)
            df = df.filter(pl.col("datetime").dt.date() == d)
            df = df.collect()
            if len(df) > 0:
                all_df.append(df)

    df_a = pl.concat(all_df, rechunk=True).sort("datetime") if all_df else pl.DataFrame()
    print(f"   方案A数据: {len(df_a)} 行")

    # 方案B：只传递目标日期的数据
    print("\n📊 方案B：只传递目标日期的数据（不加warmup数据）")
    target_dates = [date(2026, 5, 21), date(2026, 5, 22)]

    all_df_b = []
    for d in target_dates:
        p = Path(raw_path) / f"year={d.year}" / f"month={d.month:02d}" / "data.parquet"
        if p.exists():
            df = pl.scan_parquet(p)
            df = df.filter(pl.col("symbol") == symbol)
            df = df.filter(pl.col("datetime").dt.date() == d)
            df = df.collect()
            if len(df) > 0:
                all_df_b.append(df)

    df_b = pl.concat(all_df_b, rechunk=True).sort("datetime") if all_df_b else pl.DataFrame()
    print(f"   方案B数据: {len(df_b)} 行")

    # 计算因子
    calc = get_calculator()

    print("\n🔢 计算因子...")

    # 方案A：计算所有日期
    df_a_factor = calc.compute_all_factors(df_a)
    adx_a = df_a_factor.filter(pl.col("datetime").dt.date().is_in(target_dates))["adx"].to_list()
    print(f"   方案A ADX: {adx_a}")

    # 方案B：只计算目标日期
    df_b_factor = calc.compute_all_factors(df_b, target_dates=target_dates)
    adx_b = df_b_factor["adx"].to_list() if df_b_factor is not None and len(df_b_factor) > 0 else []
    print(f"   方案B ADX: {adx_b}")

    # 对比
    if adx_a and adx_b:
        print("\n📋 对比结果:")
        for i, (a, b) in enumerate(zip(adx_a, adx_b)):
            match = "✅" if abs(a - b) < 0.01 else "❌"
            print(f"   {match} K线{i+1}: 方案A={a:.2f}, 方案B={b:.2f}, 差异={abs(a-b):.4f}")


if __name__ == '__main__':
    test_dmi_with_target_dates()
