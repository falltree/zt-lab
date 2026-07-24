"""验证 per-date 优化 (compute_ic_numpy_perdate) 与 per-row (compute_ic_numpy) 一致

测试场景: Part B 的 stock_mask & idx_mask combo
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from datetime import date, timedelta
import numpy as np
import polars as pl

from sandbox.experiments.mp_native.cross_period_combo_06_ref import (
    load_daily_cs, load_min60_eod, load_close_prices,
    add_daily_quantiles, add_min60_quantiles,
    daily_state_mask, min60_state_mask,
    STATE_TYPES, IC_PERIODS, MIN_SAMPLE_COUNT, MIN_ACTIVE_PER_DAY,
)

# 导入 10_extended_combo_exploration 的函数
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "phase10",
    "/home/falltree/zt-lab/sandbox/experiments/mp_native/10_extended_combo_exploration.py"
)
phase10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase10)

EXTENDED_FACTORS = phase10.EXTENDED_FACTORS
INDEX_FILES = phase10.INDEX_FILES
INDEX_FEATURES = phase10.INDEX_FEATURES
precompute_numpy_stats = phase10.precompute_numpy_stats
precompute_state_arrays = phase10.precompute_state_arrays
precompute_stock_perdate_stats = phase10.precompute_stock_perdate_stats
compute_ic_numpy = phase10.compute_ic_numpy
compute_ic_numpy_perdate = phase10.compute_ic_numpy_perdate
load_index_ohlcv = phase10.load_index_ohlcv
compute_index_features = phase10.compute_index_features
add_index_quantiles = phase10.add_index_quantiles
index_state_mask = phase10.index_state_mask


def main():
    print("=" * 70)
    print(" 验证 per-date 优化 IC 计算 vs per-row IC 计算")
    print("=" * 70)

    # 1. 加载少量数据进行快速验证
    start_date = date(2025, 1, 2)
    end_date = date(2026, 6, 30)
    factors = EXTENDED_FACTORS

    print(f"\n[1] 加载数据 ({start_date} ~ {end_date})...")
    daily_df = load_daily_cs(start_date, end_date, factors)
    min60_df = load_min60_eod(start_date, end_date, factors)
    closes = load_close_prices(start_date, end_date)

    df = daily_df.join(min60_df, on=["date", "symbol"], how="inner")
    df = df.join(closes.select(
        ["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
        + [f"_rr_{n}d" for n in IC_PERIODS]
    ), on=["date", "symbol"], how="inner")
    df = df.sort(["date", "symbol"])
    print(f"  join 后: {len(df)} 行")

    # 2. 添加分位 + 预计算
    print(f"\n[2] 添加 rolling 分位...")
    for f in factors:
        df = add_daily_quantiles(df, f)
        df = add_min60_quantiles(df, f)

    # 3. 加载一个指数并 join
    print(f"\n[3] 加载 hs300 指数...")
    idx_key = "hs300"
    idx_df = load_index_ohlcv(idx_key, start_date - timedelta(days=300), end_date)
    idx_df = compute_index_features(idx_df)
    for feat in INDEX_FEATURES:
        idx_df = add_index_quantiles(idx_df, feat)
    idx_df = idx_df.rename({f: f"idx_{f}" for f in INDEX_FEATURES})
    idx_df = idx_df.select(["date"] + [f"idx_{f}" for f in INDEX_FEATURES]
                           + [c for c in idx_df.columns if c.startswith("_idx_")])

    df_b = df.join(idx_df, on="date", how="inner").sort(["date", "symbol"])
    print(f"  join 后: {len(df_b)} 行")

    # 4. 预计算
    print(f"\n[4] 预计算 numpy stats + 状态数组 + per-date 统计...")
    np_stats = precompute_numpy_stats(df_b)
    print(f"  n_dates: {np_stats['n_dates']}")

    stock_arrays = precompute_state_arrays(df_b, factors)
    stock_perdate_stats = precompute_stock_perdate_stats(stock_arrays, np_stats)

    # 预计算 idx_mask per-date (对齐到 np_stats 的 unique_dates)
    n_dates_b = np_stats["n_dates"]
    dates_b = df_b["date"].to_numpy()
    unique_dates_b = dates_b[np.concatenate([[0], np.where(dates_b[:-1] != dates_b[1:])[0] + 1])]
    idx_dates = idx_df["date"].to_numpy()
    date_to_idx_row = {d: i for i, d in enumerate(idx_dates)}
    idx_row_per_date = np.array([date_to_idx_row.get(d, -1) for d in unique_dates_b], dtype=np.int64)
    valid_date_mask = idx_row_per_date >= 0

    idx_mask_per_date_arrays = {}
    for feat in INDEX_FEATURES:
        for state in STATE_TYPES:
            raw_mask = idx_df.select(
                index_state_mask(feat, state).cast(pl.Boolean).alias("_m")
            )["_m"].to_numpy()
            aligned = np.zeros(n_dates_b, dtype=bool)
            aligned[valid_date_mask] = raw_mask[idx_row_per_date[valid_date_mask]]
            idx_mask_per_date_arrays[(feat, state)] = aligned

    # 5. 对比测试: 选 6 个 combo, 对比 per-row vs per-date
    print(f"\n[5] 对比测试 (per-row vs per-date)...")
    test_combos = [
        ("rsi1", "extreme_low", "ret_5d", "extreme_low"),
        ("macd", "trend_up", "rsi_14", "extreme_high"),
        ("k", "break_up_p30", "above_ma20", "trend_up"),
        ("vol", "extreme_high", "vol_20d", "trend_dn"),
        ("cci", "break_down_p70", "ret_20d", "extreme_low"),
        ("dif", "trend_dn", "above_ma5", "break_up_p30"),
    ]

    max_diff = 0.0
    n_match = 0
    n_total = 0
    for factor, d_state, feat, idx_state in test_combos:
        stock_key = f"_ds_{factor}_{d_state}"

        # per-row (ground truth)
        mask = stock_arrays[stock_key] & idx_mask_per_date_arrays[(feat, idx_state)][np_stats["date_idx"]]
        ic_row = compute_ic_numpy(mask, np_stats)

        # per-date (optimized)
        ic_perdate = compute_ic_numpy_perdate(
            stock_perdate_stats[stock_key],
            idx_mask_per_date_arrays[(feat, idx_state)],
            np_stats,
        )

        n_total += 1
        if ic_row is None and ic_perdate is None:
            print(f"  {factor}/{d_state} × {feat}/{idx_state}: both None ✓")
            n_match += 1
            continue
        if ic_row is None or ic_perdate is None:
            print(f"  {factor}/{d_state} × {feat}/{idx_state}: MISMATCH (one None)")
            print(f"    per-row: {ic_row}")
            print(f"    per-date: {ic_perdate}")
            continue

        diff = abs(ic_row["fused_ic"] - ic_perdate["fused_ic"])
        diff_t3 = abs(ic_row["ic_t3"] - ic_perdate["ic_t3"])
        diff_stab = abs(ic_row["stability"] - ic_perdate["stability"])
        diff_support = abs(ic_row["support"] - ic_perdate["support"])
        max_diff = max(max_diff, diff, diff_t3, diff_stab)
        match = "✓" if diff < 1e-6 and diff_support < 1 else "✗"
        if match == "✓":
            n_match += 1
        print(f"  {factor}/{d_state} × {feat}/{idx_state}: "
              f"fused={ic_row['fused_ic']:.6f} vs {ic_perdate['fused_ic']:.6f} "
              f"(diff={diff:.2e}, support={ic_row['support']} vs {ic_perdate['support']}) {match}")

    print(f"\n{'='*70}")
    print(f" 结果: {n_match}/{n_total} 匹配, max diff = {max_diff:.2e}")
    print(f"{'='*70}")

    # 6. 性能测试
    print(f"\n[6] 性能测试 (1000 combos)...")
    # per-row
    t0 = time.time()
    for i in range(1000):
        factor = factors[i % len(factors)]
        d_state = STATE_TYPES[i % len(STATE_TYPES)]
        feat = INDEX_FEATURES[i % len(INDEX_FEATURES)]
        idx_state = STATE_TYPES[(i // 6) % len(STATE_TYPES)]
        stock_key = f"_ds_{factor}_{d_state}"
        mask = stock_arrays[stock_key] & idx_mask_per_date_arrays[(feat, idx_state)][np_stats["date_idx"]]
        _ = compute_ic_numpy(mask, np_stats)
    t_row = time.time() - t0
    print(f"  per-row:  {t_row:.2f}s ({t_row/1000*1000:.2f}ms/combo)")

    # per-date
    t0 = time.time()
    for i in range(1000):
        factor = factors[i % len(factors)]
        d_state = STATE_TYPES[i % len(STATE_TYPES)]
        feat = INDEX_FEATURES[i % len(INDEX_FEATURES)]
        idx_state = STATE_TYPES[(i // 6) % len(STATE_TYPES)]
        stock_key = f"_ds_{factor}_{d_state}"
        _ = compute_ic_numpy_perdate(
            stock_perdate_stats[stock_key],
            idx_mask_per_date_arrays[(feat, idx_state)],
            np_stats,
        )
    t_perdate = time.time() - t0
    print(f"  per-date: {t_perdate:.2f}s ({t_perdate/1000*1000:.2f}ms/combo)")
    print(f"  加速比: {t_row/t_perdate:.1f}x")


if __name__ == "__main__":
    main()
