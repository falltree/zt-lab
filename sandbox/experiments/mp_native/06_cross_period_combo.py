"""MP-Native Phase 6: 日线×60min 跨周期 combo 事件探索

用户明确要求: "需要日线+60分钟数据协同作用, 从日线因子轨迹和60分钟因子轨迹探索
日线因子加上60分钟因子的combo事件, 临界事件, 然后用有效的事件来组合成genome和物种"

本阶段探索 (不复用旧版逻辑, 全新数据驱动):
  1. 日线因子轨迹 → 6 状态 (extreme_low/high, break_up_p30/down_p70, trend_up/dn)
  2. 60min 因子轨迹 → 2 种状态:
     a. 15:00 bar 因子值的 6 状态 (EOD 状态, 20日 rolling)
     b. 日内 4 bar 特征的 6 状态 (intraday_mom, lunch_shift 等, Phase 1 特征)
  3. 跨周期 combo 事件:
     a. 日线因子状态 × 60min 同因子 EOD 状态 (同因子跨周期共振)
     b. 日线因子状态 × 60min 同因子日内特征状态 (日线×日内特征)
     c. 日线因子A 状态 × 60min 因子B EOD 状态 (跨因子跨周期)
  4. 临界事件: break_up_p30 / break_down_p70 跨周期共振 (状态改变关键点)
  5. IC 分析筛选有效 combo 事件

试点因子: rsi1, macd, k, vol, cci (5个)
时间范围: 2025-01-02 ~ 2026-06-30 (与 Phase 1-5 一致, 便于对比)

输入:
  - storage/cs/daily/ (日线 CS, 33 因子)
  - storage/cs/min60/ (60min CS, 33 因子, 4 bar)
  - storage/raw/daily/ (收盘价 + 前向收益)

输出:
  - sandbox/experiments/mp_native/cross_period_combo_ic.parquet (全量 IC)
  - sandbox/experiments/mp_native/cross_period_combo_screened.parquet (筛选后)
  - sandbox/experiments/mp_native/cross_period_report.txt (报告)

用法:
  python3 sandbox/experiments/mp_native/06_cross_period_combo.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path
from datetime import date, timedelta, time as dtime
from itertools import product, combinations

import polars as pl
import numpy as np
import importlib.util

from core.path_guard import PathGuard

# 动态导入 Phase 2 的 IC 计算框架 (复用基础计算, 不复用逻辑)
_spec2 = importlib.util.spec_from_file_location(
    "phase2",
    str(Path(__file__).parent / "02_intraday_event_ic.py")
)
phase2 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(phase2)

load_close_prices = phase2.load_close_prices
compute_ic_from_mask = phase2.compute_ic_from_mask
IC_PERIODS = phase2.IC_PERIODS

# 动态导入 Phase 3 的 fast IC
_spec3 = importlib.util.spec_from_file_location(
    "phase3",
    str(Path(__file__).parent / "03_combo_genome_discovery.py")
)
phase3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(phase3)
compute_ic_from_mask_fast = phase3.compute_ic_from_mask_fast

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
CS_MIN60_DIR = PROJECT_ROOT / "storage" / "cs" / "min60"

# 试点因子
PILOT_FACTORS = ["rsi1", "macd", "k", "vol", "cci"]

# 状态类型 (6 状态)
STATE_TYPES = ["extreme_low", "extreme_high", "break_up_p30", "break_down_p70", "trend_up", "trend_dn"]

# 分位数 Z 值
Z_P10 = -1.282
Z_P30 = -0.524
Z_P70 = 0.524
Z_P90 = 1.282

# Rolling 窗口
ROLL_WINDOW_D = 120  # 日线
ROLL_WINDOW_M = 20   # 60min (15:00 bar 按日频)


# ============== 数据加载 ==============

def _list_parquet_files(start, end, base_dir):
    files = []
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_daily_cs(start_date, end_date, factors, warmup_days=200):
    """加载日线 CS 因子"""
    warmup_start = start_date - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    df = pl.read_parquet(files, columns=["symbol", "date"] + factors)
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    df = df.rename({f: f"d_{f}" for f in factors})
    return df


def load_min60_eod(start_date, end_date, factors, warmup_days=200):
    """加载 60min CS 的 15:00 bar (EOD 状态)"""
    warmup_start = start_date - timedelta(days=warmup_days)
    files = _list_parquet_files(warmup_start, end_date, CS_MIN60_DIR)
    dfs = []
    for f in files:
        try:
            m60 = pl.read_parquet(f, columns=["symbol", "datetime"] + factors)
            m60 = m60.filter(pl.col("datetime").dt.time() == dtime(15, 0))
            if m60.is_empty():
                continue
            m60 = m60.with_columns(pl.col("datetime").dt.date().alias("date"))
            m60 = m60.drop("datetime")
            m60 = m60.rename({f: f"m_{f}" for f in factors})
            dfs.append(m60)
        except Exception:
            continue
    if not dfs:
        return pl.DataFrame()
    df = pl.concat(dfs, how="diagonal_relaxed")
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    return df


# ============== 分位 + 状态掩码 ==============

def add_daily_quantiles(df, factor):
    """为日线因子添加 rolling 分位列"""
    c = pl.col(f"d_{factor}")
    rm = c.rolling_mean(ROLL_WINDOW_D).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW_D).over("symbol")
    exprs = [
        (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_d_p10_{factor}"),
        (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_d_p30_{factor}"),
        (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_d_p70_{factor}"),
        (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_d_p90_{factor}"),
        c.diff().over("symbol").cast(pl.Float32).alias(f"_d_delta_{factor}"),
    ]
    return df.with_columns(exprs)


def add_min60_quantiles(df, factor):
    """为 60min EOD 因子添加 rolling 分位列 (20日窗口)"""
    c = pl.col(f"m_{factor}")
    rm = c.rolling_mean(ROLL_WINDOW_M).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW_M).over("symbol")
    exprs = [
        (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_m_p10_{factor}"),
        (rm + Z_P30 * rs).cast(pl.Float32).alias(f"_m_p30_{factor}"),
        (rm + Z_P70 * rs).cast(pl.Float32).alias(f"_m_p70_{factor}"),
        (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_m_p90_{factor}"),
        c.diff().over("symbol").cast(pl.Float32).alias(f"_m_delta_{factor}"),
    ]
    return df.with_columns(exprs)


def drop_quantiles(df, factor):
    """删除分位列"""
    cols = [c for c in df.columns if c.startswith(f"_d_p") or c.startswith(f"_m_p")
            or c.startswith(f"_d_delta_") or c.startswith(f"_m_delta_")]
    return df.drop([c for c in cols if factor in c])


def daily_state_mask(factor, state):
    """日线因子状态掩码"""
    val = pl.col(f"d_{factor}")
    p10 = pl.col(f"_d_p10_{factor}")
    p30 = pl.col(f"_d_p30_{factor}")
    p70 = pl.col(f"_d_p70_{factor}")
    p90 = pl.col(f"_d_p90_{factor}")
    delta = pl.col(f"_d_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev > p70) & (val <= p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()


def min60_state_mask(factor, state):
    """60min EOD 因子状态掩码"""
    val = pl.col(f"m_{factor}")
    p10 = pl.col(f"_m_p10_{factor}")
    p30 = pl.col(f"_m_p30_{factor}")
    p70 = pl.col(f"_m_p70_{factor}")
    p90 = pl.col(f"_m_p90_{factor}")
    delta = pl.col(f"_m_delta_{factor}")
    prev = val.shift(1).over("symbol")
    not_null = val.is_not_null()
    if state == "extreme_low":
        return (val <= p10) & not_null & p10.is_not_null()
    elif state == "extreme_high":
        return (val >= p90) & not_null & p90.is_not_null()
    elif state == "break_up_p30":
        return (prev < p30) & (val >= p30) & not_null & p30.is_not_null() & prev.is_not_null()
    elif state == "break_down_p70":
        return (prev > p70) & (val <= p70) & not_null & p70.is_not_null() & prev.is_not_null()
    elif state == "trend_up":
        return (delta > 0) & delta.is_not_null()
    elif state == "trend_dn":
        return (delta < 0) & delta.is_not_null()


# ============== 跨周期 combo 探索 ==============

def explore_cross_period_combos(df, factors):
    """探索日线×60min 跨周期 combo

    三类 combo:
      A. 同因子跨周期: 日线状态 × 60min 同因子 EOD 状态 (5因子 × 6×6 = 180)
      B. 跨因子跨周期: 日线因子A状态 × 60min 因子B EOD 状态 (C(5,2)×2 × 6×6 = 720)
      C. 临界共振: 日线 break × 60min break (5因子 × 2×2 = 20, 临界事件)
    """
    results = []

    # === A. 同因子跨周期 combo ===
    print(f"\n  [A] 同因子跨周期 combo: {len(factors)}因子 × 6日线状态 × 6 60min状态 = {len(factors)*36}")
    t0 = time.time()
    n_a = 0
    for factor in factors:
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                mask = daily_state_mask(factor, d_state) & min60_state_mask(factor, m_state)
                ic_data = compute_ic_from_mask_fast(df, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "same_factor_cross_period"
                ic_data["factor_a"] = factor
                ic_data["factor_b"] = factor
                ic_data["period_a"] = "daily"
                ic_data["period_b"] = "min60_eod"
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{factor}_{d_state}__M_{factor}_{m_state}"
                results.append(ic_data)
                n_a += 1
        elapsed = time.time() - t0
        print(f"    {factor} 完成 ({n_a} 累计, {elapsed:.1f}s)")

    # === B. 跨因子跨周期 combo ===
    print(f"\n  [B] 跨因子跨周期 combo: C({len(factors)},2)×2 × 6×6 = {len(list(combinations(factors,2)))*2*36}")
    t0 = time.time()
    n_b = 0
    for fa, fb in combinations(factors, 2):
        # 日线 fa × 60min fb
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                mask = daily_state_mask(fa, d_state) & min60_state_mask(fb, m_state)
                ic_data = compute_ic_from_mask_fast(df, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "cross_factor_cross_period"
                ic_data["factor_a"] = fa
                ic_data["factor_b"] = fb
                ic_data["period_a"] = "daily"
                ic_data["period_b"] = "min60_eod"
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{fa}_{d_state}__M_{fb}_{m_state}"
                results.append(ic_data)
                n_b += 1
        # 日线 fb × 60min fa
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                mask = daily_state_mask(fb, d_state) & min60_state_mask(fa, m_state)
                ic_data = compute_ic_from_mask_fast(df, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "cross_factor_cross_period"
                ic_data["factor_a"] = fb
                ic_data["factor_b"] = fa
                ic_data["period_a"] = "daily"
                ic_data["period_b"] = "min60_eod"
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{fb}_{d_state}__M_{fa}_{m_state}"
                results.append(ic_data)
                n_b += 1
        elapsed = time.time() - t0
        print(f"    {fa}×{fb} 完成 ({n_b} 累计, {elapsed:.1f}s)")

    # === C. 临界共振事件 (break 跨周期共振) ===
    print(f"\n  [C] 临界共振: 日线break × 60minbreak (5因子 × 2×2 = 20)")
    break_states = ["break_up_p30", "break_down_p70"]
    for factor in factors:
        for d_state in break_states:
            for m_state in break_states:
                mask = daily_state_mask(factor, d_state) & min60_state_mask(factor, m_state)
                ic_data = compute_ic_from_mask_fast(df, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "critical_breakout_resonance"
                ic_data["factor_a"] = factor
                ic_data["factor_b"] = factor
                ic_data["period_a"] = "daily"
                ic_data["period_b"] = "min60_eod"
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"CRIT_{factor}_{d_state}__{m_state}"
                results.append(ic_data)

    return results


# ============== 主流程 ==============

def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 6: 日线×60min 跨周期 combo 事件探索")
    print(f"{'='*70}")
    print(f" 试点因子: {PILOT_FACTORS}")
    print(f" 状态类型: {STATE_TYPES}")

    # 1. 加载数据
    print(f"\n[1/4] 加载数据")
    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 7)
    print(f"  时间范围: {start_date} ~ {end_date}")

    print(f"  加载日线 CS...")
    daily_cs = load_daily_cs(start_date, end_date, PILOT_FACTORS)
    print(f"  日线 CS: {len(daily_cs)} 行")

    print(f"  加载 60min EOD CS...")
    min60_eod = load_min60_eod(start_date, end_date, PILOT_FACTORS)
    print(f"  60min EOD: {len(min60_eod)} 行")

    print(f"  加载收盘价 + 前向收益...")
    closes = load_close_prices(start_date, end_date)

    # join
    df = closes.select(["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
                       + [f"_rr_{n}d" for n in IC_PERIODS])
    df = df.join(daily_cs, on=["date", "symbol"], how="inner")
    df = df.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    print(f"  join 后: {len(df)} 行")

    # 2. 添加分位列
    print(f"\n[2/4] 添加 rolling 分位列")
    for factor in PILOT_FACTORS:
        df = add_daily_quantiles(df, factor)
        df = add_min60_quantiles(df, factor)
    print(f"  完成 (日线 {ROLL_WINDOW_D}日, 60min {ROLL_WINDOW_M}日)")

    # 3. 探索跨周期 combo
    print(f"\n[3/4] 探索跨周期 combo")
    results = explore_cross_period_combos(df, PILOT_FACTORS)
    print(f"\n  总 combo 数: {len(results)}")

    if not results:
        print("  ✗ 无有效 combo")
        return

    # 4. IC 分析 + 筛选
    print(f"\n[4/4] IC 分析 + 筛选")
    ic_df = pl.DataFrame(results)

    # 筛选条件 (与 Phase 2 一致)
    IC_THRESHOLD = 0.003
    STABILITY_THRESHOLD = 0.45
    SUPPORT_MIN = 30

    screened = ic_df.filter(
        (pl.col("fused_ic").abs() > IC_THRESHOLD)
        & (pl.col("stability") > STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
    ).sort("fused_ic", descending=True)

    print(f"  筛选后 (|IC|>{IC_THRESHOLD}, stab>{STABILITY_THRESHOLD}, support>={SUPPORT_MIN}): {len(screened)} 个 combo")

    # 按 combo_type 统计
    print(f"\n  按 combo 类型统计:")
    type_stats = screened.group_by("combo_type").agg(
        pl.len().alias("n"),
        pl.col("fused_ic").mean().alias("avg_ic"),
        pl.col("stability").mean().alias("avg_stab"),
        pl.col("support").mean().alias("avg_support"),
    ).sort("n", descending=True)
    print(type_stats)

    # 保存
    ic_path = OUTPUT_DIR / "cross_period_combo_ic.parquet"
    ic_df.write_parquet(str(ic_path))
    print(f"\n  全量 IC: {ic_path} ({len(ic_df)} 行)")

    screened_path = OUTPUT_DIR / "cross_period_combo_screened.parquet"
    screened.write_parquet(str(screened_path))
    print(f"  筛选后: {screened_path} ({len(screened)} 行)")

    # Top 20 combo
    print(f"\n{'='*100}")
    print(f" Top 20 跨周期 combo (按 |fused_ic| 排序)")
    print(f"{'='*100}")
    print(f"  {'event_signature':<55} {'fused_ic':>9} {'stab':>6} {'support':>8} {'type':<30}")
    print(f"  {'-'*55} {'-'*9} {'-'*6} {'-'*8} {'-'*30}")
    for r in screened.head(20).iter_rows(named=True):
        sig = r["event_signature"]
        if len(sig) > 55:
            sig = sig[:52] + "..."
        print(f"  {sig:<55} {r['fused_ic']:>9.4f} {r['stability']:>6.2f} {r['support']:>8} {r['combo_type']:<30}")

    # 临界事件分析
    print(f"\n{'='*70}")
    print(f" 临界共振事件 (break 跨周期共振)")
    print(f"{'='*70}")
    crit = screened.filter(pl.col("combo_type") == "critical_breakout_resonance")
    if len(crit) > 0:
        print(f"  有效临界事件: {len(crit)} 个")
        for r in crit.iter_rows(named=True):
            print(f"  {r['event_signature']:<50} IC={r['fused_ic']:>7.4f} stab={r['stability']:.2f} support={r['support']}")
    else:
        print(f"  无有效临界事件 (筛选条件太严)")

    # 保存报告
    report_path = OUTPUT_DIR / "cross_period_report.txt"
    report_lines = []
    report_lines.append("="*70)
    report_lines.append(" MP-Native Phase 6: 日线×60min 跨周期 combo 报告")
    report_lines.append("="*70)
    report_lines.append("")
    report_lines.append(f"试点因子: {PILOT_FACTORS}")
    report_lines.append(f"时间范围: {start_date} ~ {end_date}")
    report_lines.append(f"总 combo 数: {len(ic_df)}")
    report_lines.append(f"筛选后: {len(screened)} (|IC|>{IC_THRESHOLD}, stab>{STABILITY_THRESHOLD})")
    report_lines.append("")
    report_lines.append("Top 20 跨周期 combo:")
    for r in screened.head(20).iter_rows(named=True):
        report_lines.append(f"  {r['event_signature']:<55} IC={r['fused_ic']:>7.4f} stab={r['stability']:.2f} support={r['support']}")
    report_lines.append("")
    report_lines.append("按 combo 类型统计:")
    for r in type_stats.iter_rows(named=True):
        report_lines.append(f"  {r['combo_type']:<35} n={r['n']:>4} avg_ic={r['avg_ic']:.4f} avg_stab={r['avg_stab']:.2f}")

    PathGuard.write_bytes(report_path, "\n".join(report_lines).encode("utf-8"))
    print(f"\n  报告: {report_path}")

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
