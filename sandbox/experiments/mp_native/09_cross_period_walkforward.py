"""MP-Native Phase 9: 跨周期物种 2022-2026 Walkforward 验证

用户要求: "用更长时间, 2022-2026 的数据进行跨周期新物种的 walkforward 验证"

本阶段 (严格无前视 walkforward):
  - 数据范围: 2022-01-01 ~ 2026-06-30 (4.5 年)
  - 7 个扩展型 walkforward 窗口, 每窗口 6 个月测试期
  - 每窗口: 训练期发现有效 combo + 构建物种 → 测试期应用

Walkforward 窗口设计 (扩展型, 训练窗口不断扩大):
  Window 1: Train 2022-01 ~ 2022-12, Test 2023-01 ~ 2023-06
  Window 2: Train 2022-01 ~ 2023-06, Test 2023-07 ~ 2023-12
  Window 3: Train 2022-01 ~ 2023-12, Test 2024-01 ~ 2024-06
  Window 4: Train 2022-01 ~ 2024-06, Test 2024-07 ~ 2024-12
  Window 5: Train 2022-01 ~ 2024-12, Test 2025-01 ~ 2025-06
  Window 6: Train 2022-01 ~ 2025-06, Test 2025-07 ~ 2025-12
  Window 7: Train 2022-01 ~ 2025-12, Test 2026-01 ~ 2026-06

严格无前视设计:
  1. combo IC 筛选: 用训练期数据计算 IC, 筛选有效 combo
  2. 物种定义: 5 物种的 state_pairs + combo_types 是固定的 (基于物理意义, 不是数据拟合)
  3. rolling 分位: 用测试期数据计算 (120日日线, 20日60min, 时间序列因果性)
  4. 物种得分权重: 用训练期筛选的 combo 的 |fused_ic|

每窗口流程:
  Phase A (训练期):
    1. 加载训练期数据 (日线 CS + 60min EOD + 收盘价 + 前向收益)
    2. 计算 rolling 分位
    3. 探索 908 个 combo 的 IC
    4. 筛选有效 combo (|IC|>0.003, stab>0.45, support>=30)
    5. 用固定物种定义将有效 combo 分类到 5 个物种

  Phase B (测试期):
    1. 加载测试期数据 (含 warmup 120 日用于 rolling 分位)
    2. 计算 rolling 分位 (测试期数据, 时间因果)
    3. 为训练期筛选的有效 combo 生成 mask
    4. 计算物种得分 (用训练期的 fused_ic 作为权重)
    5. 选 top20 (物种内 rank 归一化 + 跨物种多样性)
    6. 计算测试期收益

输入:
  - storage/cs/daily/ (日线 CS, 2022-2026)
  - storage/cs/min60/ (60min CS, 2022-2026)
  - storage/raw/daily/ (收盘价 + 前向收益)

输出:
  - sandbox/experiments/mp_native/walkforward_cross_results.parquet (每窗口测试期每日收益)
  - sandbox/experiments/mp_native/walkforward_cross_top20.parquet (每窗口测试期 top20)
  - sandbox/experiments/mp_native/walkforward_cross_summary.txt (报告)

用法:
  python3 sandbox/experiments/mp_native/09_cross_period_walkforward.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
import gc
from pathlib import Path
from datetime import date, timedelta, time as dtime

import polars as pl
import numpy as np
import importlib.util

from core.path_guard import PathGuard

# 动态导入 Phase 6 (跨周期 combo 探索的基础计算)
_spec6 = importlib.util.spec_from_file_location(
    "phase6",
    str(Path(__file__).parent / "06_cross_period_combo.py")
)
phase6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(phase6)

load_daily_cs = phase6.load_daily_cs
load_min60_eod = phase6.load_min60_eod
add_daily_quantiles = phase6.add_daily_quantiles
add_min60_quantiles = phase6.add_min60_quantiles
daily_state_mask = phase6.daily_state_mask
min60_state_mask = phase6.min60_state_mask
PILOT_FACTORS = phase6.PILOT_FACTORS
STATE_TYPES = phase6.STATE_TYPES

# 动态导入 Phase 2 的 load_close_prices
_spec2 = importlib.util.spec_from_file_location(
    "phase2",
    str(Path(__file__).parent / "02_intraday_event_ic.py")
)
phase2 = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(phase2)
load_close_prices = phase2.load_close_prices
IC_PERIODS = phase2.IC_PERIODS

# 动态导入 Phase 3 的 fast IC
_spec3 = importlib.util.spec_from_file_location(
    "phase3",
    str(Path(__file__).parent / "03_combo_genome_discovery.py"
))
phase3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(phase3)
compute_ic_from_mask_fast = phase3.compute_ic_from_mask_fast

# 动态导入 Phase 7 的物种分类 + 选股函数
_spec7 = importlib.util.spec_from_file_location(
    "phase7",
    str(Path(__file__).parent / "07_cross_period_species.py"
))
phase7 = importlib.util.module_from_spec(_spec7)
_spec7.loader.exec_module(phase7)
CROSS_SPECIES_DEFINITIONS = phase7.CROSS_SPECIES_DEFINITIONS
classify_combo_to_species = phase7.classify_combo_to_species
select_top20_per_species = phase7.select_top20_per_species
select_final_top20_diverse = phase7.select_final_top20_diverse

# 动态导入 Phase 5 的回测函数
_spec5 = importlib.util.spec_from_file_location(
    "phase5",
    str(Path(__file__).parent / "05_mp_native_backtest.py"
))
phase5 = importlib.util.module_from_spec(_spec5)
_spec5.loader.exec_module(phase5)
backtest_top20 = phase5.backtest_top20
backtest_baseline = phase5.backtest_baseline

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "mp_native"


# ============== Walkforward 窗口定义 ==============

# 7 个扩展型 walkforward 窗口 (训练窗口不断扩大, 测试窗口 6 个月)
WALKFORWARD_WINDOWS = [
    {"id": 1, "train": (date(2022, 1, 1), date(2022, 12, 31)), "test": (date(2023, 1, 1), date(2023, 6, 30))},
    {"id": 2, "train": (date(2022, 1, 1), date(2023, 6, 30)), "test": (date(2023, 7, 1), date(2023, 12, 31))},
    {"id": 3, "train": (date(2022, 1, 1), date(2023, 12, 31)), "test": (date(2024, 1, 1), date(2024, 6, 30))},
    {"id": 4, "train": (date(2022, 1, 1), date(2024, 6, 30)), "test": (date(2024, 7, 1), date(2024, 12, 31))},
    {"id": 5, "train": (date(2022, 1, 1), date(2024, 12, 31)), "test": (date(2025, 1, 1), date(2025, 6, 30))},
    {"id": 6, "train": (date(2022, 1, 1), date(2025, 6, 30)), "test": (date(2025, 7, 1), date(2025, 12, 31))},
    {"id": 7, "train": (date(2022, 1, 1), date(2025, 12, 31)), "test": (date(2026, 1, 1), date(2026, 6, 30))},
]

# 筛选常量 (与 Phase 6 一致)
IC_THRESHOLD = 0.003
STABILITY_THRESHOLD = 0.45
SUPPORT_MIN = 30


# ============== Phase A: 训练期 - 发现有效 combo + 构建物种 ==============

def explore_combos_for_training(df_train: pl.DataFrame) -> pl.DataFrame:
    """在训练期数据上探索 908 个 combo 的 IC, 筛选有效 combo

    Args:
        df_train: 训练期数据 (含日线+60min 因子值 + rolling 分位 + 前向收益)

    Returns:
        筛选后的有效 combo DataFrame (含 event_signature, factor_a/b, state_a/b, fused_ic, ...)
    """
    from itertools import combinations

    results = []

    # A. 同因子跨周期 combo (5因子 × 6×6 = 180)
    for factor in PILOT_FACTORS:
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                mask = daily_state_mask(factor, d_state) & min60_state_mask(factor, m_state)
                ic_data = compute_ic_from_mask_fast(df_train, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "same_factor_cross_period"
                ic_data["factor_a"] = factor
                ic_data["factor_b"] = factor
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{factor}_{d_state}__M_{factor}_{m_state}"
                results.append(ic_data)

    # B. 跨因子跨周期 combo (C(5,2)×2 × 6×6 = 720)
    for fa, fb in combinations(PILOT_FACTORS, 2):
        # 日线 fa × 60min fb
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                mask = daily_state_mask(fa, d_state) & min60_state_mask(fb, m_state)
                ic_data = compute_ic_from_mask_fast(df_train, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "cross_factor_cross_period"
                ic_data["factor_a"] = fa
                ic_data["factor_b"] = fb
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{fa}_{d_state}__M_{fb}_{m_state}"
                results.append(ic_data)
        # 日线 fb × 60min fa
        for d_state in STATE_TYPES:
            for m_state in STATE_TYPES:
                mask = daily_state_mask(fb, d_state) & min60_state_mask(fa, m_state)
                ic_data = compute_ic_from_mask_fast(df_train, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "cross_factor_cross_period"
                ic_data["factor_a"] = fb
                ic_data["factor_b"] = fa
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"D_{fb}_{d_state}__M_{fa}_{m_state}"
                results.append(ic_data)

    # C. 临界共振 (5因子 × 2×2 = 20)
    break_states = ["break_up_p30", "break_down_p70"]
    for factor in PILOT_FACTORS:
        for d_state in break_states:
            for m_state in break_states:
                mask = daily_state_mask(factor, d_state) & min60_state_mask(factor, m_state)
                ic_data = compute_ic_from_mask_fast(df_train, mask)
                if ic_data is None:
                    continue
                ic_data["combo_type"] = "critical_breakout_resonance"
                ic_data["factor_a"] = factor
                ic_data["factor_b"] = factor
                ic_data["state_a"] = d_state
                ic_data["state_b"] = m_state
                ic_data["event_signature"] = f"CRIT_{factor}_{d_state}__{m_state}"
                results.append(ic_data)

    if not results:
        return pl.DataFrame()

    ic_df = pl.DataFrame(results)
    screened = ic_df.filter(
        (pl.col("fused_ic").abs() > IC_THRESHOLD)
        & (pl.col("stability") > STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
    )
    return screened


def build_species_from_combos(combo_df: pl.DataFrame) -> pl.DataFrame:
    """将筛选的有效 combo 分类到 5 个物种 (复用 Phase 7 的固定物种定义)

    Returns:
        DataFrame [species_id, event_signature, combo_type, factor_a, factor_b,
                   state_a, state_b, fused_ic, weight]
        weight = |fused_ic|
    """
    rows = []
    for r in combo_df.iter_rows(named=True):
        sp_list = classify_combo_to_species(r)
        for sp_id in sp_list:
            rows.append({
                "species_id": sp_id,
                "event_signature": r["event_signature"],
                "combo_type": r["combo_type"],
                "factor_a": r["factor_a"],
                "factor_b": r["factor_b"],
                "state_a": r["state_a"],
                "state_b": r["state_b"],
                "fused_ic": r["fused_ic"],
                "weight": abs(r["fused_ic"]),
            })
    return pl.DataFrame(rows)


# ============== Phase B: 测试期 - 应用物种 + 选股 + 回测 ==============

def apply_species_on_test(df_test: pl.DataFrame,
                           species_event_map: pl.DataFrame) -> pl.DataFrame:
    """在测试期数据上应用训练期构建的物种, 计算 top20

    Args:
        df_test: 测试期数据 (含 rolling 分位)
        species_event_map: 训练期构建的物种 → combo 映射

    Returns:
        final_top20 DataFrame [date, final_rank, species_id, symbol, species_score, norm_score]
    """
    if species_event_map.is_empty():
        return pl.DataFrame()

    # 1. 为所有有效 combo 生成 mask
    unique_combos = species_event_map.select([
        "event_signature", "factor_a", "factor_b", "state_a", "state_b"
    ]).unique()

    for r in unique_combos.iter_rows(named=True):
        sig = r["event_signature"]
        fa, sa = r["factor_a"], r["state_a"]
        fb, sb = r["factor_b"], r["state_b"]
        mask = daily_state_mask(fa, sa) & min60_state_mask(fb, sb)
        df_test = df_test.with_columns(mask.cast(pl.Boolean).alias(f"_mask_{sig}"))

    # 2. 计算每个物种的得分
    species_events = {}
    for r in species_event_map.iter_rows(named=True):
        sp_id = r["species_id"]
        if sp_id not in species_events:
            species_events[sp_id] = {
                "events": [],
                "total_weight": 0.0,
                "sum_ic": 0.0,
                "n_events": 0,
            }
        sig = r["event_signature"]
        mask_col = f"_mask_{sig}"
        species_events[sp_id]["events"].append({
            "signature": sig,
            "mask_col": mask_col,
            "weight": r["weight"],
            "fused_ic": r["fused_ic"],
        })
        species_events[sp_id]["total_weight"] += r["weight"]
        species_events[sp_id]["sum_ic"] += r["fused_ic"]
        species_events[sp_id]["n_events"] += 1

    all_scores = []
    for sp_id, info in species_events.items():
        avg_ic = info["sum_ic"] / info["n_events"] if info["n_events"] > 0 else 0
        ic_sign = 1.0 if avg_ic > 0 else -1.0
        total_weight = info["total_weight"]

        if total_weight <= 0:
            continue

        # 检查 mask 列是否存在
        valid_events = [ev for ev in info["events"] if ev["mask_col"] in df_test.columns]
        if not valid_events:
            continue

        trigger_cols = []
        for i, ev in enumerate(valid_events):
            col_name = f"_trig_{sp_id}_{i}"
            df_test = df_test.with_columns(
                (pl.col(ev["mask_col"]).cast(pl.Float32) * float(ev["weight"])).alias(col_name)
            )
            trigger_cols.append(col_name)

        score_expr = sum(pl.col(c) for c in trigger_cols) / float(total_weight) * ic_sign
        df_test = df_test.with_columns(score_expr.cast(pl.Float32).alias(f"_score_{sp_id}"))
        df_test = df_test.drop(trigger_cols)

        sp_scores = df_test.select([
            "date", "symbol",
            pl.col(f"_score_{sp_id}").alias("species_score"),
            pl.lit(sp_id).alias("species_id"),
        ]).filter(pl.col("species_score").abs() > 1e-6)
        all_scores.append(sp_scores)

    if not all_scores:
        return pl.DataFrame()

    scores_df = pl.concat(all_scores, how="diagonal_relaxed")

    # 3. 选 top20 (物种内 rank 归一化 + 跨物种多样性)
    top20_df = select_top20_per_species(scores_df, top_n=20)
    if top20_df.is_empty():
        return pl.DataFrame()

    n_species = top20_df["species_id"].n_unique()
    final_top20 = select_final_top20_diverse(top20_df, n_species=n_species, top_n=20)

    return final_top20


# ============== 数据加载 (复用 Phase 6) ==============

def load_data_for_period(start_date: date, end_date: date,
                          warmup_days: int = 200) -> pl.DataFrame:
    """加载指定时间段的日线 CS + 60min EOD + 收盘价 + 前向收益

    Args:
        start_date: 目标开始日期 (不含 warmup)
        end_date: 结束日期
        warmup_days: warmup 天数 (用于 rolling 分位)
    """
    warmup_start = start_date - timedelta(days=warmup_days)

    print(f"    加载日线 CS...")
    daily_cs = load_daily_cs(start_date, end_date, PILOT_FACTORS, warmup_days=warmup_days)

    print(f"    加载 60min EOD CS...")
    min60_eod = load_min60_eod(start_date, end_date, PILOT_FACTORS, warmup_days=warmup_days)

    print(f"    加载收盘价 + 前向收益...")
    closes = load_close_prices(start_date, end_date)

    # join
    df = closes.select(["date", "symbol"] + [f"fwd_ret_{n}d" for n in IC_PERIODS]
                       + [f"_rr_{n}d" for n in IC_PERIODS])
    df = df.join(daily_cs, on=["date", "symbol"], how="inner")
    df = df.join(min60_eod, on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])

    return df


def add_quantiles_for_factors(df: pl.DataFrame) -> pl.DataFrame:
    """为所有试点因子添加日线 + 60min 的 rolling 分位列"""
    for factor in PILOT_FACTORS:
        df = add_daily_quantiles(df, factor)
        df = add_min60_quantiles(df, factor)
    return df


# ============== 单窗口处理 ==============

def process_window(window: dict) -> dict:
    """处理单个 walkforward 窗口

    Returns:
        dict with window_id, train_stats, test_result, test_top20
    """
    win_id = window["id"]
    train_start, train_end = window["train"]
    test_start, test_end = window["test"]

    print(f"\n{'='*70}")
    print(f" Window {win_id}")
    print(f"  Train: {train_start} ~ {train_end}")
    print(f"  Test:  {test_start} ~ {test_end}")
    print(f"{'='*70}")

    # ===== Phase A: 训练期 =====
    print(f"\n  [Phase A] 训练期: 发现有效 combo + 构建物种")
    t0 = time.time()

    print(f"  加载训练期数据 (warmup 200日)...")
    df_train = load_data_for_period(train_start, train_end, warmup_days=200)
    print(f"    训练期数据: {len(df_train)} 行")

    print(f"  添加 rolling 分位...")
    df_train = add_quantiles_for_factors(df_train)

    print(f"  探索 combo IC (908 个候选)...")
    t_combo = time.time()
    combo_screened = explore_combos_for_training(df_train)
    print(f"    筛选后有效 combo: {len(combo_screened)} 个 ({time.time()-t_combo:.1f}s)")

    print(f"  分类到物种...")
    species_event_map = build_species_from_combos(combo_screened)
    n_species = species_event_map["species_id"].n_unique() if not species_event_map.is_empty() else 0
    print(f"    物种映射: {len(species_event_map)} 条, {n_species} 个物种")

    # 物种统计
    if not species_event_map.is_empty():
        sp_stats = species_event_map.group_by("species_id").agg(
            pl.len().alias("n_events"),
            pl.col("fused_ic").mean().alias("avg_ic"),
        ).sort("species_id")
        print(f"    物种分布:")
        print(sp_stats)

    # 释放训练期数据
    del df_train
    gc.collect()

    train_elapsed = time.time() - t0
    print(f"  训练期耗时: {train_elapsed:.1f}s")

    # ===== Phase B: 测试期 =====
    print(f"\n  [Phase B] 测试期: 应用物种 + 选股 + 回测")
    t0 = time.time()

    if species_event_map.is_empty():
        print(f"  ⚠ 无有效物种, 跳过测试期")
        return {
            "window_id": win_id,
            "train_start": train_start, "train_end": train_end,
            "test_start": test_start, "test_end": test_end,
            "n_combos": 0, "n_species": 0,
            "test_result": None, "test_top20": pl.DataFrame(),
        }

    print(f"  加载测试期数据 (warmup 200日用于 rolling 分位)...")
    df_test = load_data_for_period(test_start, test_end, warmup_days=200)
    print(f"    测试期数据: {len(df_test)} 行")

    print(f"  添加 rolling 分位...")
    df_test = add_quantiles_for_factors(df_test)

    print(f"  应用物种 + 计算 top20...")
    final_top20 = apply_species_on_test(df_test, species_event_map)
    print(f"    测试期 top20: {len(final_top20)} 行")

    # 释放测试期数据
    del df_test
    gc.collect()

    if final_top20.is_empty():
        print(f"  ⚠ 测试期无 top20, 跳过回测")
        return {
            "window_id": win_id,
            "train_start": train_start, "train_end": train_end,
            "test_start": test_start, "test_end": test_end,
            "n_combos": len(combo_screened), "n_species": n_species,
            "test_result": None, "test_top20": pl.DataFrame(),
        }

    # 添加 window_id
    final_top20 = final_top20.with_columns(pl.lit(win_id).alias("window_id"))

    # 回测
    print(f"  回测测试期 top20...")
    # 加载测试期的收盘价 (用于回测)
    closes_test = load_close_prices(test_start, test_end)
    test_result = backtest_top20(final_top20, closes_test, label=f"window_{win_id}")
    baseline_result = backtest_baseline(closes_test, final_top20)

    print(f"    测试期 Top20: T+1={test_result['avg_1d']*100:.3f}% T+5={test_result['avg_5d']*100:.3f}% Sharpe={test_result['sharpe']:.2f}")
    print(f"    基准:         T+1={baseline_result['avg_1d']*100:.3f}% T+5={baseline_result['avg_5d']*100:.3f}% Sharpe={baseline_result['sharpe']:.2f}")
    excess_1d = test_result['avg_1d'] - baseline_result['avg_1d']
    excess_5d = test_result['avg_5d'] - baseline_result['avg_5d']
    print(f"    超额:         T+1={excess_1d*100:+.3f}% T+5={excess_5d*100:+.3f}%")

    test_elapsed = time.time() - t0
    print(f"  测试期耗时: {test_elapsed:.1f}s")

    return {
        "window_id": win_id,
        "train_start": train_start, "train_end": train_end,
        "test_start": test_start, "test_end": test_end,
        "n_combos": len(combo_screened), "n_species": n_species,
        "test_result": test_result,
        "baseline_result": baseline_result,
        "test_top20": final_top20,
    }


# ============== 主流程 ==============

def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" MP-Native Phase 9: 跨周期物种 2022-2026 Walkforward 验证")
    print(f"{'='*70}")
    print(f" 窗口数: {len(WALKFORWARD_WINDOWS)}")
    print(f" 试点因子: {PILOT_FACTORS}")
    print(f" 物种定义: {list(CROSS_SPECIES_DEFINITIONS.keys())}")

    # 处理每个窗口
    all_results = []
    all_top20 = []
    for window in WALKFORWARD_WINDOWS:
        result = process_window(window)
        all_results.append(result)
        if not result["test_top20"].is_empty():
            all_top20.append(result["test_top20"])

    # 合并所有测试期 top20
    print(f"\n{'='*70}")
    print(f" 汇总所有窗口")
    print(f"{'='*70}")

    if not all_top20:
        print("  ✗ 无有效测试期 top20")
        return

    combined_top20 = pl.concat(all_top20, how="diagonal_relaxed")
    print(f"  合并 top20: {len(combined_top20)} 行")
    print(f"  覆盖: {combined_top20['date'].min()} ~ {combined_top20['date'].max()}")

    # 整体回测 (所有测试期合并)
    print(f"\n  整体回测 (所有测试期合并):")
    overall_start = combined_top20["date"].min()
    overall_end = combined_top20["date"].max()
    closes_all = load_close_prices(overall_start, overall_end)
    overall_result = backtest_top20(combined_top20, closes_all, label="walkforward_overall")
    baseline_overall = backtest_baseline(closes_all, combined_top20)

    print(f"    交易日: {overall_result['n_days']}")
    print(f"    Walkforward Top20: T+1={overall_result['avg_1d']*100:.3f}% T+3={overall_result['avg_3d']*100:.3f}% T+5={overall_result['avg_5d']*100:.3f}%")
    print(f"    累计: T+1={overall_result['cum_ret_1d']*100-100:.1f}% T+5={overall_result['cum_ret_5d']*100-100:.1f}%")
    print(f"    Sharpe: {overall_result['sharpe']:.2f}  最大回撤: {overall_result['max_drawdown']*100:.1f}%")
    print(f"    基准:         T+1={baseline_overall['avg_1d']*100:.3f}% T+5={baseline_overall['avg_5d']*100:.3f}% Sharpe={baseline_overall['sharpe']:.2f}")
    excess_1d = overall_result['avg_1d'] - baseline_overall['avg_1d']
    excess_3d = overall_result['avg_3d'] - baseline_overall['avg_3d']
    excess_5d = overall_result['avg_5d'] - baseline_overall['avg_5d']
    print(f"    超额:         T+1={excess_1d*100:+.3f}% T+3={excess_3d*100:+.3f}% T+5={excess_5d*100:+.3f}%")

    # 每窗口稳定性分析
    print(f"\n  每窗口超额收益稳定性:")
    print(f"    {'window':<8} {'test_period':<25} {'n_combo':>8} {'n_sp':>5} {'T+1':>8} {'T+5':>8} {'exT+1':>8} {'exT+5':>8} {'sharpe':>7}")
    print(f"    {'-'*8} {'-'*25} {'-'*8} {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*7}")
    for r in all_results:
        if r["test_result"] is None:
            print(f"    W{r['window_id']:<7} {str(r['test_start'])[:10]}~{str(r['test_end'])[:10]:<14} {r['n_combos']:>8} {r['n_species']:>5} (无数据)")
            continue
        tr = r["test_result"]
        br = r["baseline_result"]
        ex1 = tr['avg_1d'] - br['avg_1d']
        ex5 = tr['avg_5d'] - br['avg_5d']
        test_period = f"{str(r['test_start'])[:10]}~{str(r['test_end'])[:10]}"
        print(f"    W{r['window_id']:<7} {test_period:<25} {r['n_combos']:>8} {r['n_species']:>5} {tr['avg_1d']*100:>7.3f}% {tr['avg_5d']*100:>7.3f}% {ex1*100:>+7.3f}% {ex5*100:>+7.3f}% {tr['sharpe']:>7.2f}")

    # 保存结果
    print(f"\n{'='*70}")
    print(f" 保存结果")
    print(f"{'='*70}")

    # 合并每日收益
    daily_rets = []
    for r in all_results:
        if r["test_result"] is not None:
            df_ret = r["test_result"]["daily_ret_df"].with_columns(
                pl.lit(r["window_id"]).alias("window_id")
            )
            daily_rets.append(df_ret)

    if daily_rets:
        all_ret_df = pl.concat(daily_rets, how="diagonal_relaxed")
        ret_path = OUTPUT_DIR / "walkforward_cross_results.parquet"
        all_ret_df.write_parquet(str(ret_path))
        print(f"  每日收益: {ret_path} ({len(all_ret_df)} 行)")

    # 保存 top20
    top20_path = OUTPUT_DIR / "walkforward_cross_top20.parquet"
    combined_top20.write_parquet(str(top20_path))
    print(f"  Top20: {top20_path} ({len(combined_top20)} 行)")

    # 保存报告
    report_path = OUTPUT_DIR / "walkforward_cross_summary.txt"
    report_lines = []
    report_lines.append("="*70)
    report_lines.append(" MP-Native Phase 9: 跨周期物种 2022-2026 Walkforward 验证报告")
    report_lines.append("="*70)
    report_lines.append("")
    report_lines.append(f"窗口数: {len(WALKFORWARD_WINDOWS)} (扩展型, 训练窗口不断扩大)")
    report_lines.append(f"试点因子: {PILOT_FACTORS}")
    report_lines.append(f"物种定义: {list(CROSS_SPECIES_DEFINITIONS.keys())}")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 整体 Walkforward 回测 (所有测试期合并)")
    report_lines.append("-" * 70)
    report_lines.append(f"  回测区间: {overall_start} ~ {overall_end} ({overall_result['n_days']} 交易日)")
    report_lines.append(f"  Walkforward Top20:")
    report_lines.append(f"    T+1: avg={overall_result['avg_1d']*100:.3f}% win={overall_result['win_1d']*100:.1f}%")
    report_lines.append(f"    T+3: avg={overall_result['avg_3d']*100:.3f}% win={overall_result['win_3d']*100:.1f}%")
    report_lines.append(f"    T+5: avg={overall_result['avg_5d']*100:.3f}% win={overall_result['win_5d']*100:.1f}%")
    report_lines.append(f"    累计: T+1={overall_result['cum_ret_1d']*100-100:.1f}% T+5={overall_result['cum_ret_5d']*100-100:.1f}%")
    report_lines.append(f"    最大回撤: {overall_result['max_drawdown']*100:.1f}%  Sharpe: {overall_result['sharpe']:.2f}")
    report_lines.append(f"  基准 (全市场等权):")
    report_lines.append(f"    T+1: avg={baseline_overall['avg_1d']*100:.3f}%  T+5: avg={baseline_overall['avg_5d']*100:.3f}%")
    report_lines.append(f"    Sharpe: {baseline_overall['sharpe']:.2f}")
    report_lines.append(f"  超额收益:")
    report_lines.append(f"    T+1: {excess_1d*100:+.3f}%")
    report_lines.append(f"    T+3: {excess_3d*100:+.3f}%")
    report_lines.append(f"    T+5: {excess_5d*100:+.3f}%")
    report_lines.append("")
    report_lines.append("-" * 70)
    report_lines.append(" 每窗口超额收益稳定性")
    report_lines.append("-" * 70)
    report_lines.append(f"  {'window':<8} {'test_period':<25} {'n_combo':>8} {'n_sp':>5} {'T+1':>8} {'T+5':>8} {'exT+1':>8} {'exT+5':>8} {'sharpe':>7}")
    for r in all_results:
        if r["test_result"] is None:
            report_lines.append(f"  W{r['window_id']:<7} {str(r['test_start'])[:10]}~{str(r['test_end'])[:10]:<14} {r['n_combos']:>8} {r['n_species']:>5} (无数据)")
            continue
        tr = r["test_result"]
        br = r["baseline_result"]
        ex1 = tr['avg_1d'] - br['avg_1d']
        ex5 = tr['avg_5d'] - br['avg_5d']
        test_period = f"{str(r['test_start'])[:10]}~{str(r['test_end'])[:10]}"
        report_lines.append(f"  W{r['window_id']:<7} {test_period:<25} {r['n_combos']:>8} {r['n_species']:>5} {tr['avg_1d']*100:>7.3f}% {tr['avg_5d']*100:>7.3f}% {ex1*100:>+7.3f}% {ex5*100:>+7.3f}% {tr['sharpe']:>7.2f}")
    report_lines.append("")
    report_lines.append("="*70)
    report_lines.append(" 结论")
    report_lines.append("="*70)

    # 统计正超额窗口数
    n_positive_t1 = sum(1 for r in all_results if r["test_result"] is not None
                        and (r["test_result"]["avg_1d"] - r["baseline_result"]["avg_1d"]) > 0)
    n_positive_t5 = sum(1 for r in all_results if r["test_result"] is not None
                        and (r["test_result"]["avg_5d"] - r["baseline_result"]["avg_5d"]) > 0)
    n_valid = sum(1 for r in all_results if r["test_result"] is not None)

    report_lines.append(f"  正超额窗口: T+1 {n_positive_t1}/{n_valid}, T+5 {n_positive_t5}/{n_valid}")
    if excess_5d > 0:
        report_lines.append(f"  ✓ Walkforward 整体 T+5 超额收益为正 ({excess_5d*100:.3f}%)")
    else:
        report_lines.append(f"  ✗ Walkforward 整体 T+5 超额收益为负 ({excess_5d*100:.3f}%)")
    if overall_result["sharpe"] > baseline_overall["sharpe"]:
        report_lines.append(f"  ✓ Sharpe 优于基准 ({overall_result['sharpe']:.2f} vs {baseline_overall['sharpe']:.2f})")
    else:
        report_lines.append(f"  ✗ Sharpe 不及基准 ({overall_result['sharpe']:.2f} vs {baseline_overall['sharpe']:.2f})")

    report_text = "\n".join(report_lines) + "\n"
    PathGuard.write_bytes(report_path, report_text.encode("utf-8"))
    print(f"  报告: {report_path}")

    # 打印结论
    print(f"\n{'='*70}")
    print(f" 结论")
    print(f"{'='*70}")
    print(f"  正超额窗口: T+1 {n_positive_t1}/{n_valid}, T+5 {n_positive_t5}/{n_valid}")
    if excess_5d > 0:
        print(f"  ✓ Walkforward 整体 T+5 超额收益为正 ({excess_5d*100:.3f}%)")
    else:
        print(f"  ✗ Walkforward 整体 T+5 超额收益为负 ({excess_5d*100:.3f}%)")
    if overall_result["sharpe"] > baseline_overall["sharpe"]:
        print(f"  ✓ Sharpe 优于基准 ({overall_result['sharpe']:.2f} vs {baseline_overall['sharpe']:.2f})")
    else:
        print(f"  ✗ Sharpe 不及基准 ({overall_result['sharpe']:.2f} vs {baseline_overall['sharpe']:.2f})")

    elapsed = time.time() - t0
    print(f"\n[完成] 总耗时: {elapsed:.1f}s ({elapsed/60:.1f}分钟)")


if __name__ == "__main__":
    main()
