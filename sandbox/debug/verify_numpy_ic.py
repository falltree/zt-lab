"""验证 numpy 向量化 IC 计算与 polars 版本一致

测试: 对几个已知 combo, 比较 compute_ic_binary_fast (polars) 和 compute_ic_numpy (numpy)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import importlib.util
from pathlib import Path
from datetime import date

import polars as pl
import numpy as np

# 动态导入 Phase 10 脚本
_spec = importlib.util.spec_from_file_location(
    "phase10",
    str(Path("/home/falltree/zt-lab/sandbox/experiments/mp_native/10_extended_combo_exploration.py")),
)
p10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p10)

# 复用 Phase 6 的数据加载
from sandbox.experiments.mp_native.cross_period_combo_06_ref import (
    load_daily_cs, load_min60_eod, load_close_prices,
    add_daily_quantiles, add_min60_quantiles,
    daily_state_mask, min60_state_mask,
    STATE_TYPES, IC_PERIODS, MIN_SAMPLE_COUNT, MIN_ACTIVE_PER_DAY,
    ROLL_WINDOW_D, ROLL_WINDOW_M,
)


def main():
    print(f"\n{'='*70}")
    print(f" 验证 numpy IC vs polars IC")
    print(f"{'='*70}")

    # 1. 加载数据
    start_date = date(2025, 1, 2)
    end_date = date(2026, 6, 30)
    factors = ["rsi1", "macd", "k", "vol", "cci", "dif", "adx"]

    print(f"  加载数据 ({start_date} ~ {end_date}, {len(factors)} 因子)...")
    daily_cs = load_daily_cs(start_date, end_date, factors)
    min60_eod = load_min60_eod(start_date, end_date, factors)
    closes = load_close_prices(start_date, end_date)

    df = closes.select(["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
                       + [f"_rr_{n}d" for n in IC_PERIODS])
    df = df.join(daily_cs, on=["date", "symbol"], how="inner")
    df = df.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.sort(["date", "symbol"])
    print(f"  join 后: {len(df)} 行")

    # 2. 添加 rolling 分位
    for factor in factors:
        df = add_daily_quantiles(df, factor)
        df = add_min60_quantiles(df, factor)

    # 3. 预计算
    daily_stats = p10.compute_daily_stats(df)
    np_stats = p10.precompute_numpy_stats(df)
    state_arrays = p10.precompute_state_arrays(df, factors)

    # 4. 对比测试: 选择几个 combo
    test_combos = [
        ("rsi1", "rsi1", "extreme_low", "extreme_low"),
        ("rsi1", "rsi1", "break_up_p30", "trend_up"),
        ("macd", "macd", "extreme_high", "extreme_high"),
        ("rsi1", "macd", "trend_up", "extreme_low"),
        ("k", "vol", "break_down_p70", "trend_dn"),
        ("dif", "adx", "extreme_low", "break_up_p30"),
    ]

    print(f"\n{'='*90}")
    print(f"  {'combo':<55} {'polars IC':>10} {'numpy IC':>10} {'diff':>10}")
    print(f"{'='*90}")

    max_diff = 0.0
    for fa, fb, sa, sb in test_combos:
        # polars 版本
        mask_expr = daily_state_mask(fa, sa) & min60_state_mask(fb, sb)
        ic_polars = p10.compute_ic_binary_fast(df, mask_expr, daily_stats)

        # numpy 版本
        mask_np = state_arrays[f"_ds_{fa}_{sa}"] & state_arrays[f"_ms_{fb}_{sb}"]
        ic_numpy = p10.compute_ic_numpy(mask_np, np_stats)

        if ic_polars is None and ic_numpy is None:
            print(f"  D_{fa}_{sa}__M_{fb}_{sb:<25}  {'None':>10} {'None':>10} {'--':>10}")
            continue
        if ic_polars is None or ic_numpy is None:
            pv = "None" if ic_polars is None else f"{ic_polars['fused_ic']:.6f}"
            nv = "None" if ic_numpy is None else f"{ic_numpy['fused_ic']:.6f}"
            print(f"  D_{fa}_{sa}__M_{fb}_{sb:<25}  {pv:>10} {nv:>10} {'MISMATCH':>10}")
            continue

        diff = abs(ic_polars["fused_ic"] - ic_numpy["fused_ic"])
        max_diff = max(max_diff, diff)
        sig = f"D_{fa}_{sa}__M_{fb}_{sb}"
        print(f"  {sig:<55} {ic_polars['fused_ic']:>10.6f} {ic_numpy['fused_ic']:>10.6f} {diff:>10.6f}")
        # 详细对比
        for key in ["fused_ic", "ic_t1", "ic_t3", "ic_t5", "stability", "support", "n_months"]:
            pv = ic_polars[key]
            nv = ic_numpy[key]
            d = abs(pv - nv)
            if d > 1e-4:
                print(f"    ⚠ {key}: polars={pv:.6f} numpy={nv:.6f} diff={d:.6f}")

    print(f"\n  最大差异: {max_diff:.6f}")
    if max_diff < 1e-4:
        print(f"  ✓ 验证通过 (numpy IC 与 polars IC 一致)")
    else:
        print(f"  ✗ 验证失败 (差异过大)")


if __name__ == "__main__":
    main()
