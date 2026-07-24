#!/usr/bin/env python3
"""
验证rebuild后的因子计算结果是否正确
对比通达信的正确值
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
import numpy as np
from core.path_guard import PathGuard
from engines.factors.validated_factor_calculator import get_calculator


def verify_daily():
    """验证日线因子"""
    print("=" * 80)
    print("验证日线因子 - 000637 20260522")
    print("=" * 80)
    
    symbol = "000637"
    target_date = date(2026, 5, 22)
    
    # 从factor缓存读取
    factor_path = PathGuard.get_factor_path("daily")
    df = pl.DataFrame()
    for year_dir in sorted(factor_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p = month_dir / "data.parquet"
            if not p.exists():
                continue
            part = pl.read_parquet(p)
            part = part.filter(pl.col("symbol") == symbol)
            if len(part) > 0:
                df = pl.concat([df, part], rechunk=True)
    
    if len(df) == 0:
        print("❌ 无数据")
        return
    
    df = df.sort("date")
    row = df.filter(pl.col("date") == target_date)
    if len(row) == 0:
        print(f"❌ 无 {target_date} 数据")
        return
    
    adx_val = row["adx"][0]
    print(f"  factor缓存 adx = {adx_val:.2f}")
    print(f"  通达信正确值 adx = 39.41")
    print(f"  差异: {abs(float(adx_val) - 39.41):.4f}")
    print(f"  {'✅ 正确' if abs(float(adx_val) - 39.41) < 0.1 else '❌ 错误'}")
    
    # 从raw全量重新计算
    print("\n--- 从raw全量重新计算 ---")
    raw_path = PathGuard.get_raw_path("daily")
    raw_parts = []
    for year_dir in sorted(raw_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p = month_dir / "data.parquet"
            if not p.exists():
                continue
            part = pl.read_parquet(p)
            part = part.filter(pl.col("symbol") == symbol)
            if len(part) > 0:
                raw_parts.append(part)
    
    if raw_parts:
        raw_df = pl.concat(raw_parts, rechunk=True)
        raw_df = raw_df.sort("date")
        print(f"  raw数据: {len(raw_df)} 行, 日期范围: {raw_df['date'][0]} ~ {raw_df['date'][-1]}")
        
        calc = get_calculator()
        df_factor = calc.compute_all_factors(raw_df)
        row2 = df_factor.filter(pl.col("date") == target_date)
        if len(row2) > 0:
            adx_val2 = row2["adx"][0]
            print(f"  全量计算 adx = {adx_val2:.2f}")
            print(f"  通达信正确值 adx = 39.41")
            print(f"  {'✅ 正确' if abs(float(adx_val2) - 39.41) < 0.1 else '❌ 错误'}")


def verify_min60():
    """验证60分钟因子"""
    print("\n" + "=" * 80)
    print("验证60分钟因子 - 000711 20260522")
    print("=" * 80)
    
    symbol = "000711"
    target_date = date(2026, 5, 22)
    
    # 通达信正确值
    correct = {
        "10:30": {"adx": 72.73, "zl12": 168964.81, "rsi3": 43.96},
        "11:30": {"adx": 69.94, "zl12": 171188.47, "rsi3": 47.22},
        "14:00": {"adx": 67.92, "zl12": 180201.81, "rsi3": 50.71},
        "15:00": {"adx": 65.9, "zl12": 185054.63, "rsi3": 50.71},
    }
    
    # 从factor缓存读取
    factor_path = PathGuard.get_factor_path("min60")
    df = pl.DataFrame()
    for year_dir in sorted(factor_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p = month_dir / "data.parquet"
            if not p.exists():
                continue
            part = pl.read_parquet(p)
            part = part.filter(pl.col("symbol") == symbol)
            if len(part) > 0:
                df = pl.concat([df, part], rechunk=True)
    
    if len(df) == 0:
        print("❌ 无数据")
        return
    
    df = df.sort("datetime")
    rows = df.filter(pl.col("datetime").dt.date() == target_date)
    if len(rows) == 0:
        print(f"❌ 无 {target_date} 数据")
        return
    
    print("\n--- factor缓存结果 ---")
    for row in rows.iter_rows(named=True):
        t = str(row["datetime"])[11:16]
        if t in correct:
            c = correct[t]
            adx_ok = abs(float(row["adx"]) - c["adx"]) < 0.1
            zl12_ok = abs(float(row["zl12"]) - c["zl12"]) < 1.0
            rsi3_ok = abs(float(row["rsi3"]) - c["rsi3"]) < 0.1
            print(f"  {t}: adx={row['adx']:.2f}({'✅' if adx_ok else '❌'}) zl12={row['zl12']:.2f}({'✅' if zl12_ok else '❌'}) rsi3={row['rsi3']:.2f}({'✅' if rsi3_ok else '❌'})")
    
    # 从raw全量重新计算
    print("\n--- 从raw全量重新计算 ---")
    raw_path = PathGuard.get_raw_path("min60")
    raw_parts = []
    for year_dir in sorted(raw_path.glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p = month_dir / "data.parquet"
            if not p.exists():
                continue
            part = pl.read_parquet(p)
            part = part.filter(pl.col("symbol") == symbol)
            if len(part) > 0:
                raw_parts.append(part)
    
    if raw_parts:
        raw_df = pl.concat(raw_parts, rechunk=True)
        raw_df = raw_df.sort("datetime")
        print(f"  raw数据: {len(raw_df)} 行, 日期范围: {raw_df['datetime'][0]} ~ {raw_df['datetime'][-1]}")
        
        calc = get_calculator()
        df_factor = calc.compute_all_factors(raw_df)
        rows2 = df_factor.filter(pl.col("datetime").dt.date() == target_date)
        
        if len(rows2) > 0:
            for row in rows2.iter_rows(named=True):
                t = str(row["datetime"])[11:16]
                if t in correct:
                    c = correct[t]
                    adx_ok = abs(float(row["adx"]) - c["adx"]) < 0.1
                    zl12_ok = abs(float(row["zl12"]) - c["zl12"]) < 1.0
                    rsi3_ok = abs(float(row["rsi3"]) - c["rsi3"]) < 0.1
                    print(f"  {t}: adx={row['adx']:.2f}({'✅' if adx_ok else '❌'}) zl12={row['zl12']:.2f}({'✅' if zl12_ok else '❌'}) rsi3={row['rsi3']:.2f}({'✅' if rsi3_ok else '❌'})")


if __name__ == "__main__":
    verify_daily()
    verify_min60()
