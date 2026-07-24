"""ACOS 2.1-MP v2 Walkforward IC 回测 (4 项改进优化版)

v1 暴露的问题 (acos21_mp_walkforward.py):
  - 整体 T+5 = -0.185%, 胜率 45.7% (<50%), 不满足生产准入
  - 早期窗口 (W1/W3/W4) T+5 显著为负 (-1.1% / -1.7% / -2.2%)
  - 筛选事件数波动大 (W0=33 vs W3=182), 事件稳定性不足
  - 固定 MP_WEIGHT=0.3 在低 IC 窗口放大噪声

v2 4 项改进:
  1. 跨窗口 IC 一致性筛选 (Cross-Window Consistency)
     - 用前 N 个窗口的 IC 历史, 仅保留 IC 一致性 ≥ 0.6 的事件
     - 一致性 = (正 IC 窗口数 / 总窗口数)
     - 剔除"偶然正 IC"事件, 提高事件稳定性
  2. 动态 MP_WEIGHT (Confidence-Adaptive)
     - confidence = (avg_ic / 0.01) × (avg_stability / 0.7)
     - mp_weight = clip(0.3 × confidence, 0.1, 0.5)
     - 高 IC 高 stability 窗口加大 MP 贡献, 低质量窗口减小
  3. 低质量降级 (Quality Gating)
     - 筛选事件数 < 30 或 avg_ic < 0.005 时, mp_weight = 0.0
     - 跳过 MP 增强, 退化为原版 acos21 评分
  4. Regime-Aware 权重
     - 根据预测日 market_env 调整 mp_weight:
       strong  × 1.2 (趋势市 MP 反转事件更有价值)
       neutral × 1.0
       weak    × 0.6 (熊市反转事件可能失效)

窗口定义与 v1 一致 (9 个 6 个月窗口, 2022-01 ~ 2026-06)
输出: acos21_mp_v2_walkforward_top20.parquet, acos21_mp_v2_walkforward_summary.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import polars as pl
import numpy as np

from sandbox.experiments.range_v11_species import (
    load_cs_and_ohlcv,
    compute_structural_features,
    compute_trajectory_features,
    compute_m60_trajectory,
    generate_mp_events,
    load_mp_events_meta,
    WARMUP_DAYS,
    FACTOR_COLS,
    _list_parquet_files,
    CS_DAILY_DIR,
    RAW_DAILY_DIR,
)
from sandbox.experiments.acos21_mp_species import (
    predict_acos21_mp,
    _classify_mp_event_to_species,
    build_species_mp_ic_map,
    OUTPUT_PATH,
    SPECIES_ID,
    MP_WEIGHT,
)
from sandbox.experiments.acos21_mp_walkforward import (
    define_walkforward_windows,
    compute_window_mp_ic,
    screen_events,
)
from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
WF_V2_OUTPUT_PATH = OUTPUT_DIR / "acos21_mp_v2_walkforward_top20.parquet"
WF_V2_SUMMARY_PATH = OUTPUT_DIR / "acos21_mp_v2_walkforward_summary.parquet"

# ============== v2 改进参数 ==============

# 改进 1: 跨窗口 IC 一致性
CROSS_WINDOW_CONSISTENCY_THRESHOLD = 0.6  # 正 IC 窗口占比阈值
MIN_WINDOWS_FOR_CONSISTENCY = 2  # 至少有 2 个历史窗口才应用一致性筛选

# 改进 2: 动态 MP_WEIGHT
MP_WEIGHT_BASE = 0.3
MP_WEIGHT_MIN = 0.1
MP_WEIGHT_MAX = 0.5
IC_REFERENCE = 0.01  # 参考 IC 水平 (1%)
STABILITY_REFERENCE = 0.7  # 参考 stability 水平

# 改进 3: 低质量降级
MIN_SCREENED_EVENTS = 30  # 筛选事件数下限
MIN_AVG_IC = 0.005  # 平均 IC 下限

# 改进 4: Regime-Aware 权重
REGIME_WEIGHT_MULTIPLIER = {
    "strong": 1.2,
    "neutral": 1.0,
    "weak": 0.6,
}


# ============== v2 改进 1: 跨窗口 IC 一致性 ==============

def compute_cross_window_consistency(window_ic_history: dict) -> pl.DataFrame:
    """计算每个事件的跨窗口 IC 一致性

    Args:
        window_ic_history: {window_idx: ic_df}
            ic_df 包含 event_name, fused_ic 列

    Returns:
        DataFrame[event_name, consistency, avg_ic, n_positive_windows, n_total_windows]
        consistency = n_positive_windows / n_total_windows
    """
    if not window_ic_history:
        return pl.DataFrame()

    # 收集所有事件名
    all_events = set()
    for idx, ic_df in window_ic_history.items():
        if not ic_df.is_empty():
            all_events.update(ic_df["event_name"].unique().to_list())

    if not all_events:
        return pl.DataFrame()

    # 统计每个事件的跨窗口表现
    rows = []
    for ev_name in all_events:
        ics = []
        for idx in sorted(window_ic_history.keys()):
            ic_df = window_ic_history[idx]
            if ic_df.is_empty():
                continue
            row = ic_df.filter(pl.col("event_name") == ev_name)
            if not row.is_empty():
                ics.append(float(row["fused_ic"][0]))
            else:
                ics.append(0.0)  # 未筛选的事件视为 IC=0

        n_total = len(ics)
        n_positive = sum(1 for x in ics if x > 0)
        consistency = n_positive / n_total if n_total > 0 else 0.0
        avg_ic = sum(ics) / n_total if n_total > 0 else 0.0

        rows.append({
            "event_name": ev_name,
            "consistency": consistency,
            "avg_ic": avg_ic,
            "n_positive_windows": n_positive,
            "n_total_windows": n_total,
        })

    return pl.DataFrame(rows)


def filter_by_consistency(screened_df: pl.DataFrame,
                          consistency_df: pl.DataFrame,
                          min_consistency: float = CROSS_WINDOW_CONSISTENCY_THRESHOLD) -> pl.DataFrame:
    """用跨窗口一致性进一步筛选事件

    Args:
        screened_df: 单窗口筛选后的事件 (含 fused_ic, stability, support)
        consistency_df: 跨窗口一致性统计
        min_consistency: 一致性阈值

    Returns:
        筛选后 DataFrame (只保留一致性达标的事件)
    """
    if screened_df.is_empty() or consistency_df.is_empty():
        return screened_df

    # join 一致性信息
    merged = screened_df.join(
        consistency_df.select("event_name", "consistency"),
        on="event_name",
        how="left"
    )
    # 一致性缺失 (新事件) 视为 1.0 (宽容, 不惩罚新事件)
    merged = merged.with_columns(pl.col("consistency").fill_null(1.0))

    # 筛选
    filtered = merged.filter(pl.col("consistency") >= min_consistency)
    return filtered.drop("consistency")


# ============== v2 改进 2: 动态 MP_WEIGHT ==============

def compute_dynamic_mp_weight(screened_df: pl.DataFrame) -> float:
    """根据筛选事件的 IC 质量计算动态 MP_WEIGHT

    Args:
        screened_df: 当前窗口筛选后的事件

    Returns:
        动态 mp_weight, 范围 [MP_WEIGHT_MIN, MP_WEIGHT_MAX]
    """
    if screened_df.is_empty():
        return 0.0  # 无事件 → 降级

    avg_ic = float(screened_df["fused_ic"].mean())
    avg_stability = float(screened_df["stability"].mean())

    # 改进 3: 低质量降级
    n_events = len(screened_df)
    if n_events < MIN_SCREENED_EVENTS or avg_ic < MIN_AVG_IC:
        return 0.0  # 降级为原版 acos21

    # confidence = (avg_ic / IC_REFERENCE) × (avg_stability / STABILITY_REFERENCE)
    ic_factor = min(avg_ic / IC_REFERENCE, 2.0)  # cap at 2.0
    stab_factor = min(avg_stability / STABILITY_REFERENCE, 1.5)  # cap at 1.5
    confidence = ic_factor * stab_factor

    # mp_weight = base × confidence, clip to [MIN, MAX]
    mp_weight = MP_WEIGHT_BASE * confidence
    mp_weight = max(MP_WEIGHT_MIN, min(MP_WEIGHT_MAX, mp_weight))

    return mp_weight


# ============== v2 改进 4: Regime-Aware 权重 ==============

def apply_regime_adjustment(mp_weight: float, market_env: str) -> float:
    """根据预测日 market_env 调整 mp_weight

    Args:
        mp_weight: 动态计算的基础 mp_weight
        market_env: "strong" / "neutral" / "weak"

    Returns:
        调整后的 mp_weight (clip 到 [0, MP_WEIGHT_MAX])
    """
    multiplier = REGIME_WEIGHT_MULTIPLIER.get(market_env, 1.0)
    adjusted = mp_weight * multiplier
    return min(adjusted, MP_WEIGHT_MAX)


# ============== v2 物种 IC 构建 ==============

def build_walkforward_v2_species_ic(screened_df: pl.DataFrame) -> dict:
    """从筛选后的事件构建 species → {event_name: ic} 映射 (与 v1 一致)"""
    if screened_df.is_empty():
        return {"SP_HUNTER": {}, "SP_BREAKOUT": {}, "SP_REVERSAL": {}, "SP_CITIZEN": {}}

    species_map = {"SP_HUNTER": {}, "SP_BREAKOUT": {}, "SP_REVERSAL": {}, "SP_CITIZEN": {}}

    for row in screened_df.iter_rows(named=True):
        ev_name = row["event_name"]
        factor = row.get("factor") or ""
        state = row.get("state") or ""
        category = row.get("category") or ""
        fused_ic = row["fused_ic"]

        if fused_ic <= 0:
            continue

        species_set = _classify_mp_event_to_species(factor, state, category)
        for sid in species_set:
            species_map[sid][ev_name] = fused_ic

    return species_map


# ============== 市场环境计算 (单日) ==============

def compute_market_env_for_date(df: pl.DataFrame, target_dt: date) -> str:
    """计算 target_dt 的 market_env

    Args:
        df: 预加载的 CS+OHLCV DataFrame (含 warmup, 已 sort)
        target_dt: 目标日期

    Returns:
        "strong" / "neutral" / "weak"
    """
    mkt = (
        df.sort(["symbol", "date"])
        .select("symbol", "date", "close")
        .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
        .filter(pl.col("daily_ret").is_not_null())
        .group_by("date")
        .agg([(pl.col("daily_ret") > 0).sum().alias("advancing"), pl.len().alias("total")])
        .with_columns((pl.col("advancing") / pl.col("total") * 100).rolling_mean(5).alias("advance_pct_5d"))
        .sort("date")
        .with_columns(
            pl.when(pl.col("advance_pct_5d") > 60).then(pl.lit("strong"))
             .when(pl.col("advance_pct_5d") < 40).then(pl.lit("weak"))
             .otherwise(pl.lit("neutral")).alias("market_env")
        )
    )
    target_mkt = mkt.filter(pl.col("date") == target_dt)
    if target_mkt.is_empty():
        return "neutral"
    return target_mkt["market_env"][0] or "neutral"


# ============== v2 Walkforward Replay ==============

def run_walkforward_v2_replay() -> pl.DataFrame:
    """运行 v2 walkforward replay (4 项改进)

    流程:
      Phase 1: 对每个训练窗口 W[i] (i=0~7) 计算 MP IC
      Phase 2: 对每个预测窗口 W[i] (i=1~8):
        1. 用 W[i-1] 的 IC 筛选事件
        2. 用 W[0..i-1] 的 IC 历史计算跨窗口一致性 (改进 1)
        3. 用一致性 + IC 筛选共同过滤事件
        4. 计算动态 mp_weight (改进 2 + 3)
        5. 逐日预测, 根据 market_env 调整 mp_weight (改进 4)
    """
    windows = define_walkforward_windows()
    print(f"\n[Walkforward v2] {len(windows)} 窗口: {windows[0]['start']} ~ {windows[-1]['end']}")

    # Phase 1: 计算所有训练窗口的 IC (与 v1 一致, 可缓存复用)
    window_ic = {}  # {window_idx: ic_df (全量, 未筛选)}
    window_screened = {}  # {window_idx: screened_df (单窗口筛选后)}

    print("\n=== Phase 1: 计算各窗口 MP IC ===")
    for w in windows[:-1]:  # 最后一个窗口不需要训练
        idx = w["idx"]
        s, e = w["start"], w["end"]
        print(f"\n[Window {idx}] {s} ~ {e} (训练)")
        t0 = time.time()
        ic_df = compute_window_mp_ic(s, e)
        elapsed = time.time() - t0
        if ic_df.is_empty():
            print(f"  ✗ 无 IC 数据 ({elapsed:.1f}s)")
            window_ic[idx] = pl.DataFrame()
            window_screened[idx] = pl.DataFrame()
            continue

        n_total = len(ic_df)
        n_positive = len(ic_df.filter(pl.col("fused_ic") > 0))
        screened = screen_events(ic_df)
        n_screened = len(screened)
        print(f"  总事件: {n_total}, 正IC: {n_positive}, 筛选后: {n_screened} ({elapsed:.1f}s)")

        window_ic[idx] = ic_df
        window_screened[idx] = screened
        del ic_df
        gc.collect()

    # Phase 2: walkforward 预测
    print("\n=== Phase 2: Walkforward v2 预测 (4 项改进) ===")
    all_results = []
    window_meta = []  # 记录每个预测窗口的元信息 (mp_weight, n_events 等)

    for i, w in enumerate(windows):
        if i == 0:
            print(f"\n[Window {i}] {w['start']} ~ {w['end']} (跳过, 无前序训练窗口)")
            continue

        idx = w["idx"]
        s, e = w["start"], w["end"]
        train_idx = i - 1

        # === 改进 1: 跨窗口 IC 一致性 ===
        # 用 W[0..train_idx] 的 IC 历史计算一致性
        history_ic = {k: v for k, v in window_ic.items() if k <= train_idx and not v.is_empty()}
        apply_consistency = len(history_ic) >= MIN_WINDOWS_FOR_CONSISTENCY

        consistency_df = pl.DataFrame()
        if apply_consistency:
            consistency_df = compute_cross_window_consistency(history_ic)
            print(f"\n[Window {idx}] {s} ~ {e} (用 Window {train_idx} 的 IC 预测)")
            print(f"  改进1: 跨窗口一致性筛选 (基于 {len(history_ic)} 个历史窗口)")
        else:
            print(f"\n[Window {idx}] {s} ~ {e} (用 Window {train_idx} 的 IC 预测)")
            print(f"  改进1: 历史窗口不足 ({len(history_ic)}), 跳过一致性筛选")

        # 当前窗口筛选事件
        base_screened = window_screened.get(train_idx, pl.DataFrame())
        if base_screened.is_empty():
            print(f"  ✗ 训练窗口无筛选事件, 跳过")
            continue

        # 应用一致性筛选
        if apply_consistency and not consistency_df.is_empty():
            final_screened = filter_by_consistency(base_screened, consistency_df)
            n_before = len(base_screened)
            n_after = len(final_screened)
            print(f"  一致性筛选: {n_before} → {n_after} (剔除 {n_before - n_after} 个不稳定事件)")
        else:
            final_screened = base_screened

        # === 改进 2 + 3: 动态 MP_WEIGHT + 低质量降级 ===
        base_mp_weight = compute_dynamic_mp_weight(final_screened)
        if base_mp_weight == 0.0:
            n_events = len(final_screened)
            avg_ic = float(final_screened["fused_ic"].mean()) if not final_screened.is_empty() else 0
            print(f"  改进2+3: 低质量降级 (n_events={n_events}, avg_ic={avg_ic:.4f}), mp_weight=0.0")
        else:
            avg_ic = float(final_screened["fused_ic"].mean())
            avg_stab = float(final_screened["stability"].mean())
            print(f"  改进2: 动态 MP_WEIGHT = {base_mp_weight:.3f} (avg_ic={avg_ic:.4f}, avg_stab={avg_stab:.3f})")

        # 构建 species_mp_ic
        species_ic = build_walkforward_v2_species_ic(final_screened)
        n_rev = len(species_ic.get("SP_REVERSAL", {}))
        n_cit = len(species_ic.get("SP_CITIZEN", {}))
        print(f"  物种事件数: REVERSAL={n_rev} CITIZEN={n_cit}")

        # 加载该窗口的交易日
        cs_files = _list_parquet_files(s, e, CS_DAILY_DIR)
        if not cs_files:
            print(f"  无 CS 数据, 跳过")
            continue

        trading_days = set()
        for f in cs_files:
            try:
                df_d = pl.read_parquet(f, columns=["date"])
                for d in df_d["date"].unique().to_list():
                    if s <= d <= e:
                        trading_days.add(d)
            except Exception:
                continue

        trading_days = sorted(trading_days)
        print(f"  {len(trading_days)} 个交易日")

        # 预加载该窗口数据
        print(f"  预加载数据 {s} ~ {e} (warmup {WARMUP_DAYS}天)...")
        chunk_df = load_cs_and_ohlcv(s, e, WARMUP_DAYS)
        if chunk_df.is_empty():
            print(f"  数据为空, 跳过")
            continue

        print(f"  计算特征...")
        chunk_df = compute_structural_features(chunk_df)
        chunk_df = compute_trajectory_features(chunk_df)
        chunk_df = compute_m60_trajectory(chunk_df)

        print(f"  计算事件...")
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        chunk_events = EnhancedEventEngine.compute_events(chunk_df)
        if "code" in chunk_events.columns and "symbol" not in chunk_events.columns:
            chunk_events = chunk_events.rename({"code": "symbol"})

        chunk_mp = generate_mp_events(chunk_df)
        print(f"  MP 事件: {len(chunk_mp)} 行")

        # 逐日预测 (改进 4: regime-aware)
        t0 = time.time()
        regime_stats = {"strong": 0, "neutral": 0, "weak": 0}
        regime_weights = {"strong": [], "neutral": [], "weak": []}

        for j, td in enumerate(trading_days, 1):
            date_key = td.strftime("%Y%m%d")
            try:
                # 改进 4: 根据 market_env 调整 mp_weight
                if base_mp_weight > 0:
                    env = compute_market_env_for_date(chunk_df, td)
                    daily_mp_weight = apply_regime_adjustment(base_mp_weight, env)
                    regime_stats[env] = regime_stats.get(env, 0) + 1
                    regime_weights[env].append(daily_mp_weight)
                else:
                    daily_mp_weight = 0.0

                result = predict_acos21_mp(
                    date_key, n=20,
                    preloaded_df=chunk_df,
                    preloaded_events=chunk_events,
                    preloaded_mp=chunk_mp,
                    species_mp_ic_override=species_ic,
                    mp_weight_override=daily_mp_weight,
                )
                if result is not None and not result.is_empty():
                    all_results.append(result)
                    if j % 30 == 0 or j == len(trading_days):
                        elapsed = time.time() - t0
                        print(f"  [{j}/{len(trading_days)}] {date_key}: {len(result)} 行 ({elapsed:.0f}s)")
            except Exception as e:
                print(f"  [{j}/{len(trading_days)}] {date_key} 错误: {e}")
                continue

        # 记录窗口元信息
        avg_weights = {env: (sum(ws)/len(ws) if ws else 0) for env, ws in regime_weights.items()}
        window_meta.append({
            "window_idx": idx,
            "start": s,
            "end": e,
            "train_idx": train_idx,
            "n_screened_events": len(final_screened),
            "base_mp_weight": base_mp_weight,
            "avg_mp_weight_strong": avg_weights.get("strong", 0),
            "avg_mp_weight_neutral": avg_weights.get("neutral", 0),
            "avg_mp_weight_weak": avg_weights.get("weak", 0),
            "n_days_strong": regime_stats.get("strong", 0),
            "n_days_neutral": regime_stats.get("neutral", 0),
            "n_days_weak": regime_stats.get("weak", 0),
        })

        print(f"  Regime 分布: strong={regime_stats['strong']}, neutral={regime_stats['neutral']}, weak={regime_stats['weak']}")
        if avg_weights.get("strong"):
            print(f"  Avg mp_weight: strong={avg_weights['strong']:.3f}, neutral={avg_weights['neutral']:.3f}, weak={avg_weights['weak']:.3f}")

        del chunk_df, chunk_events, chunk_mp
        gc.collect()

    if not all_results:
        print("\n[Walkforward v2] 无结果")
        return pl.DataFrame()

    final = pl.concat(all_results, how="diagonal_relaxed")
    print(f"\n[Walkforward v2 完成] 总行数: {len(final)}, 交易日数: {final['date'].n_unique()}")

    # 保存
    final = final.sort(["date", "rank"])
    final.write_parquet(str(WF_V2_OUTPUT_PATH))
    print(f"[Walkforward v2 保存] {WF_V2_OUTPUT_PATH}")

    # 保存窗口元信息
    if window_meta:
        meta_df = pl.DataFrame(window_meta)
        meta_path = OUTPUT_DIR / "acos21_mp_v2_walkforward_meta.parquet"
        meta_df.write_parquet(str(meta_path))
        print(f"[Walkforward v2 元信息保存] {meta_path}")

    return final


# ============== 评估 ==============

def evaluate_walkforward_v2(wf_result: pl.DataFrame) -> pl.DataFrame:
    """评估 v2 walkforward 结果: 按窗口和整体统计 T+N 收益"""
    from sandbox.experiments.acos21_mp_compare import load_close_prices, compute_tn_returns

    start_date = date(2022, 7, 1)
    end_date = date(2026, 7, 3)

    print(f"\n加载收盘价 {start_date} ~ {end_date}+30天...")
    closes = load_close_prices(start_date, end_date)
    if closes.is_empty():
        print("✗ 收盘价加载失败")
        return pl.DataFrame()

    print(f"  收盘价: {len(closes)} 行")

    # 统一格式
    if wf_result["date"].dtype != pl.Date:
        if wf_result["date"].dtype == pl.Utf8:
            wf_result = wf_result.with_columns(pl.col("date").str.to_date().alias("date"))
        else:
            wf_result = wf_result.with_columns(pl.col("date").cast(pl.Date).alias("date"))

    # 按 walkforward 窗口统计
    windows = define_walkforward_windows()
    summary_rows = []

    print(f"\n{'='*90}")
    print(f" Walkforward v2 评估: 按窗口 T+N 平均收益")
    print(f"{'='*90}")
    print(f"  {'窗口':<25} {'天数':>6} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'T+10':>10} {'胜率T+5':>10}")
    print(f"  {'-'*25} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for w in windows[1:]:  # 跳过 W0
        idx = w["idx"]
        s, e = w["start"], w["end"]
        window_df = wf_result.filter((pl.col("date") >= s) & (pl.col("date") <= e))
        if window_df.is_empty():
            continue

        n_days = window_df["date"].n_unique()
        row = {"window": f"W{idx} ({s}~{e})", "n_days": n_days}
        line = f"  W{idx} ({str(s)}~{str(e)})  {n_days:>6}"

        for n in [1, 3, 5, 10]:
            daily = compute_tn_returns(window_df, closes, n)
            if daily.is_empty():
                row[f"T+{n}"] = None
                line += f" {'N/A':>10}"
            else:
                valid = daily.filter(pl.col("avg_return").is_not_null())
                if valid.is_empty():
                    row[f"T+{n}"] = None
                    line += f" {'N/A':>10}"
                else:
                    avg_ret = valid["avg_return"].mean()
                    row[f"T+{n}"] = avg_ret
                    line += f" {avg_ret*100:>9.3f}%"

        # T+5 胜率
        daily5 = compute_tn_returns(window_df, closes, 5)
        if not daily5.is_empty():
            valid5 = daily5.filter(pl.col("avg_return").is_not_null())
            if not valid5.is_empty():
                win_rate = (valid5["avg_return"] > 0).mean()
                row["win_rate_T5"] = win_rate
                line += f" {win_rate*100:>9.1f}%"
            else:
                row["win_rate_T5"] = None
                line += f" {'N/A':>10}"
        else:
            row["win_rate_T5"] = None
            line += f" {'N/A':>10}"

        print(line)
        summary_rows.append(row)

    # 整体统计
    print(f"  {'-'*25} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    overall_row = {"window": "OVERALL", "n_days": wf_result["date"].n_unique()}
    line = f"  {'OVERALL':<25} {wf_result['date'].n_unique():>6}"

    for n in [1, 3, 5, 10]:
        daily = compute_tn_returns(wf_result, closes, n)
        if daily.is_empty():
            overall_row[f"T+{n}"] = None
            line += f" {'N/A':>10}"
        else:
            valid = daily.filter(pl.col("avg_return").is_not_null())
            if valid.is_empty():
                overall_row[f"T+{n}"] = None
                line += f" {'N/A':>10}"
            else:
                avg_ret = valid["avg_return"].mean()
                overall_row[f"T+{n}"] = avg_ret
                line += f" {avg_ret*100:>9.3f}%"

    daily5 = compute_tn_returns(wf_result, closes, 5)
    if not daily5.is_empty():
        valid5 = daily5.filter(pl.col("avg_return").is_not_null())
        if not valid5.is_empty():
            win_rate = (valid5["avg_return"] > 0).mean()
            overall_row["win_rate_T5"] = win_rate
            line += f" {win_rate*100:>9.1f}%"

    print(line)
    summary_rows.append(overall_row)

    summary_df = pl.DataFrame(summary_rows)
    summary_df.write_parquet(str(WF_V2_SUMMARY_PATH))
    print(f"\n  汇总保存至: {WF_V2_SUMMARY_PATH}")

    return summary_df


# ============== 三方对比: v2 vs v1 vs 全样本 ==============

def compare_v1_v2_full(wf_v2_result: pl.DataFrame):
    """对比 v2 walkforward vs v1 walkforward vs 全样本 IC vs 原版 acos21"""
    from sandbox.experiments.acos21_mp_compare import load_close_prices, compute_tn_returns

    print(f"\n{'='*90}")
    print(f" 三方对比: v2 walkforward vs v1 walkforward vs 全样本 IC vs 原版")
    print(f"{'='*90}")

    sources = {
        "acos21_mp_v2 (改进walkforward)": wf_v2_result,
    }

    # 加载 v1 walkforward
    v1_path = OUTPUT_DIR / "acos21_mp_walkforward_top20.parquet"
    if v1_path.exists():
        sources["acos21_mp_v1 (walkforward)"] = pl.read_parquet(str(v1_path))
    # 加载全样本 acos21_mp
    if OUTPUT_PATH.exists():
        sources["acos21_mp (全样本IC)"] = pl.read_parquet(str(OUTPUT_PATH))
    # 加载原版 acos21
    acos21_path = PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet"
    if acos21_path.exists():
        sources["acos21 (原版)"] = pl.read_parquet(str(acos21_path))

    start_date = date(2022, 7, 1)
    end_date = date(2026, 7, 3)
    closes = load_close_prices(start_date, end_date)

    print(f"\n  {'物种':<32} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'T+10':>10} {'胜率T+5':>10}")
    print(f"  {'-'*32} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for name, df in sources.items():
        if df is None or df.is_empty():
            continue

        if "date" not in df.columns:
            continue
        if df["date"].dtype == pl.Utf8:
            df = df.with_columns(pl.col("date").str.to_date().alias("date"))
        elif df["date"].dtype == pl.Datetime:
            df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))

        df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
        if "rank" in df.columns:
            df = df.filter(pl.col("rank") <= 20)

        if df.is_empty():
            continue

        line = f"  {name:<32}"
        for n in [1, 3, 5, 10]:
            daily = compute_tn_returns(df, closes, n)
            if daily.is_empty():
                line += f" {'N/A':>10}"
            else:
                valid = daily.filter(pl.col("avg_return").is_not_null())
                if valid.is_empty():
                    line += f" {'N/A':>10}"
                else:
                    avg_ret = valid["avg_return"].mean()
                    line += f" {avg_ret*100:>9.3f}%"

        daily5 = compute_tn_returns(df, closes, 5)
        if not daily5.is_empty():
            valid5 = daily5.filter(pl.col("avg_return").is_not_null())
            if not valid5.is_empty():
                win_rate = (valid5["avg_return"] > 0).mean()
                line += f" {win_rate*100:>9.1f}%"
            else:
                line += f" {'N/A':>10}"
        else:
            line += f" {'N/A':>10}"

        print(line)


# ============== 主流程 ==============

def main():
    print(f"\n{'='*90}")
    print(f" ACOS 2.1-MP v2 Walkforward IC 回测 (2022-2026)")
    print(f" 4 项改进: 跨窗口一致性 + 动态权重 + 低质量降级 + Regime-Aware")
    print(f"{'='*90}")

    t0 = time.time()

    # 1. 运行 v2 walkforward replay
    wf_v2_result = run_walkforward_v2_replay()

    if wf_v2_result.is_empty():
        print("\n✗ 无 v2 walkforward 结果")
        return

    elapsed = time.time() - t0
    print(f"\n[总耗时] {elapsed/60:.1f} 分钟")

    # 2. 评估
    summary = evaluate_walkforward_v2(wf_v2_result)

    # 3. 三方对比
    compare_v1_v2_full(wf_v2_result)

    print(f"\n{'='*90}")
    print(f" Walkforward v2 回测完成")
    print(f" 输出: {WF_V2_OUTPUT_PATH}")
    print(f" 汇总: {WF_V2_SUMMARY_PATH}")
    print(f"{'='*90}\n")


if __name__ == "__main__":
    main()
