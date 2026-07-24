"""ACOS 2.1-MP Walkforward IC 回测 (消除前瞻偏差)

原 acos21_mp 使用 Script 55 全样本计算的 MP IC map (2022-2026),
存在前瞻偏差 (look-ahead bias)。本脚本实现严格的 walkforward IC:

方法:
  1. 将 2022-2026 划分为 6 个月的时间窗口
  2. 对每个窗口, 用该窗口数据计算 MP 事件 IC (fused_ic, stability, support)
  3. 筛选事件: IC > 0.004, stability >= 0.55, support >= 500
  4. Walkforward: 预测窗口 W[i] 使用训练窗口 W[i-1] 的 IC
  5. 首个预测窗口 (W[1]) 用 W[0] 的 IC; W[0] 不预测

窗口划分 (6 个月):
  W0: 2022-01 ~ 2022-06  (train only)
  W1: 2022-07 ~ 2022-12  (predict with W0 IC)
  W2: 2023-01 ~ 2023-06  (predict with W1 IC)
  W3: 2023-07 ~ 2023-12  (predict with W2 IC)
  W4: 2024-01 ~ 2024-06  (predict with W3 IC)
  W5: 2024-07 ~ 2024-12  (predict with W4 IC)
  W6: 2025-01 ~ 2025-06  (predict with W5 IC)
  W7: 2025-07 ~ 2025-12  (predict with W6 IC)
  W8: 2026-01 ~ 2026-06  (predict with W7 IC)

输出:
  - sandbox/experiments/acos21_mp_walkforward_top20.parquet  (全量 top20)
  - sandbox/experiments/acos21_mp_walkforward_summary.parquet  (按窗口统计)
  - 与原版 acos21_mp (全样本 IC) 和 acos21 (无 MP) 的收益对比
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
)
from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
WF_OUTPUT_PATH = OUTPUT_DIR / "acos21_mp_walkforward_top20.parquet"
WF_SUMMARY_PATH = OUTPUT_DIR / "acos21_mp_walkforward_summary.parquet"

# IC 计算参数 (与 Script 55 一致)
IC_PERIODS = [2, 3, 4, 5]
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
IC_THRESHOLD = 0.004
STABILITY_THRESHOLD = 0.55
SUPPORT_MIN = 500
MIN_ACTIVE_PER_DAY = 5
MIN_SAMPLE_COUNT = 30


# ============== 窗口定义 ==============

def define_walkforward_windows() -> list:
    """定义 6 个月 walkforward 窗口 (2022-01 ~ 2026-06)"""
    windows = []
    starts = [
        date(2022, 1, 1), date(2022, 7, 1),
        date(2023, 1, 1), date(2023, 7, 1),
        date(2024, 1, 1), date(2024, 7, 1),
        date(2025, 1, 1), date(2025, 7, 1),
        date(2026, 1, 1),
    ]
    ends = [
        date(2022, 6, 30), date(2022, 12, 31),
        date(2023, 6, 30), date(2023, 12, 31),
        date(2024, 6, 30), date(2024, 12, 31),
        date(2025, 6, 30), date(2025, 12, 31),
        date(2026, 6, 30),
    ]
    for i, (s, e) in enumerate(zip(starts, ends)):
        windows.append({"idx": i, "start": s, "end": e})
    return windows


# ============== 窗口内 MP IC 计算 ==============

def compute_window_mp_ic(window_start: date, window_end: date) -> pl.DataFrame:
    """计算指定时间窗口内所有 MP 事件的 IC

    复用 Script 55 的 left-join 方法论:
      - 对每个事件, 用全截面 (left join) 计算日 Spearman IC
      - fused_ic = 0.2·t2 + 0.5·t3 + 0.2·t4 + 0.1·t5
      - stability = T+3 月度 IC > 0 的月份占比
      - support = 事件触发总行数

    Returns:
        DataFrame[event_name, category, factor, period, state, fused_ic, ic_t2, ic_t3,
                  ic_t4, ic_t5, stability, support]
    """
    # 1. 加载该窗口数据 (含 5 天前向收益窗口)
    fwd_end = window_end + timedelta(days=10)  # 多加载 10 天用于 t5 前向收益
    df = load_cs_and_ohlcv(window_start, fwd_end, WARMUP_DAYS)
    if df.is_empty():
        return pl.DataFrame()

    # 2. 计算特征
    df = compute_structural_features(df)
    df = compute_trajectory_features(df)
    df = compute_m60_trajectory(df)

    # 3. 计算前向收益 (shift(-n) over symbol)
    fwd_exprs = []
    for n in IC_PERIODS:
        future_close = pl.col("close").shift(-n).over("symbol")
        fwd = (future_close - pl.col("close")) / (pl.col("close") + 1e-8)
        fwd_exprs.append(fwd.cast(pl.Float32).alias(f"fwd_ret_{n}d"))
    df = df.with_columns(fwd_exprs)

    # 4. 预计算收益截面排名 (用于加速 Spearman IC)
    rank_exprs = []
    for n in IC_PERIODS:
        rank_exprs.append(
            pl.col(f"fwd_ret_{n}d").rank(method="average").over("date").alias(f"_rr_{n}d")
        )
    df = df.with_columns(rank_exprs)

    # 5. 过滤到窗口范围
    df = df.filter((pl.col("date") >= window_start) & (pl.col("date") <= window_end))

    # 6. 生成 MP 事件
    mp_events = generate_mp_events(df)
    if mp_events.is_empty():
        del df
        return pl.DataFrame()

    # 7. 加载事件元数据 (全样本, 用于获取 category/factor/period/state)
    meta_df = load_mp_events_meta()
    if meta_df.is_empty():
        del df
        return pl.DataFrame()

    # 8. 对每个事件计算 IC
    # 统一列名: df 用 "symbol", mp_events 可能用 "code" 或 "symbol"
    sym_col = "symbol" if "symbol" in mp_events.columns else "code"
    if sym_col != "code":
        mp_events = mp_events.rename({sym_col: "code"})
    # df 统一用 "code"
    if "symbol" in df.columns:
        df = df.rename({"symbol": "code"})

    # 基础数据: date, code, fwd_ret, _rr
    base_cols = ["date", "code"] + [f"fwd_ret_{n}d" for n in IC_PERIODS] + [f"_rr_{n}d" for n in IC_PERIODS]
    base = df.select(base_cols)

    # 按事件名分组
    event_names = mp_events["event_name"].unique().to_list()
    results = []

    for ev_name in event_names:
        # 事件元数据
        meta_row = meta_df.filter(pl.col("event_name") == ev_name)
        if meta_row.is_empty():
            continue
        category = meta_row["category"][0]
        factor = meta_row["factor"][0] if "factor" in meta_row.columns else ""
        period = meta_row["period"][0] if "period" in meta_row.columns else ""
        state = meta_row["state"][0] if "state" in meta_row.columns else ""

        # 事件触发行
        ev = mp_events.filter(pl.col("event_name") == ev_name).select(["date", "code"]).unique()
        n_total = len(ev)
        if n_total < MIN_SAMPLE_COUNT:
            continue

        ev = ev.with_columns(pl.lit(1, dtype=pl.Int8).alias("_ev_active"))

        # left join 全截面
        joined = base.join(ev, on=["date", "code"], how="left")
        joined = joined.with_columns(pl.col("_ev_active").fill_null(0))
        joined = joined.with_columns(
            pl.col("_ev_active").rank(method="average").over("date").alias("_ra")
        )

        period_ics = {}
        monthly_data = {}

        for n in IC_PERIODS:
            ret_col = f"fwd_ret_{n}d"
            rr_col = f"_rr_{n}d"
            daily = (
                joined.filter(pl.col(ret_col).is_not_null())
                .group_by("date")
                .agg([
                    pl.len().alias("n"),
                    pl.col("_ev_active").sum().alias("na"),
                    (pl.col("_ra") * pl.col(rr_col)).mean().alias("ear"),
                    pl.col("_ra").mean().alias("ea"),
                    pl.col(rr_col).mean().alias("er"),
                    (pl.col("_ra") ** 2).mean().alias("ea2"),
                    (pl.col(rr_col) ** 2).mean().alias("er2"),
                ])
            )
            daily = daily.with_columns([
                (pl.col("ea2") - pl.col("ea") ** 2).alias("va"),
                (pl.col("er2") - pl.col("er") ** 2).alias("vr"),
            ])
            daily = daily.filter(
                (pl.col("na") >= MIN_ACTIVE_PER_DAY)
                & (pl.col("n") >= 10)
                & (pl.col("va") > 1e-8)
                & (pl.col("vr") > 1e-8)
            )
            if daily.is_empty():
                period_ics[n] = 0.0
                monthly_data[n] = []
                continue

            daily = daily.with_columns(
                ((pl.col("ear") - pl.col("ea") * pl.col("er")) /
                 (pl.col("va").sqrt() * pl.col("vr").sqrt())).alias("dic")
            )
            period_ics[n] = float(daily["dic"].mean())

            # 月度 IC (用于 stability, 基于 T+3)
            if n == 3:
                monthly = (
                    daily.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
                    .group_by("ym")
                    .agg(pl.col("dic").mean().alias("mic"))
                )
                monthly_data[n] = monthly["mic"].to_list()

        # 融合 IC
        fused = (
            FUSION_WEIGHTS["t2"] * period_ics[2]
            + FUSION_WEIGHTS["t3"] * period_ics[3]
            + FUSION_WEIGHTS["t4"] * period_ics[4]
            + FUSION_WEIGHTS["t5"] * period_ics[5]
        )

        t3_monthly = monthly_data.get(3, [])
        stability = sum(1 for x in t3_monthly if x > 0) / len(t3_monthly) if t3_monthly else 0.0

        results.append({
            "event_name": ev_name,
            "category": category,
            "factor": factor,
            "period": period,
            "state": state,
            "fused_ic": float(fused),
            "ic_t2": float(period_ics[2]),
            "ic_t3": float(period_ics[3]),
            "ic_t4": float(period_ics[4]),
            "ic_t5": float(period_ics[5]),
            "stability": float(stability),
            "support": int(n_total),
        })

        del joined
    del df, mp_events, base
    gc.collect()

    if not results:
        return pl.DataFrame()

    return pl.DataFrame(results)


def screen_events(ic_df: pl.DataFrame) -> pl.DataFrame:
    """筛选事件: IC > 0.004, stability >= 0.55, support >= 500"""
    if ic_df.is_empty():
        return ic_df
    return ic_df.filter(
        (pl.col("fused_ic") > IC_THRESHOLD)
        & (pl.col("stability") >= STABILITY_THRESHOLD)
        & (pl.col("support") >= SUPPORT_MIN)
    )


def build_walkforward_species_ic(screened_df: pl.DataFrame) -> dict:
    """从筛选后的事件构建 species → {event_name: ic} 映射"""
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


# ============== Walkforward Replay ==============

def run_walkforward_replay() -> pl.DataFrame:
    """运行 walkforward IC replay

    对每个预测窗口 W[i] (i >= 1):
      1. 用 W[i-1] 数据计算 MP IC
      2. 筛选事件
      3. 构建 species_mp_ic
      4. 对 W[i] 内每个交易日运行 predict_acos21_mp
    """
    windows = define_walkforward_windows()
    print(f"\n[Walkforward] {len(windows)} 窗口: {windows[0]['start']} ~ {windows[-1]['end']}")

    # 预计算所有训练窗口的 IC (W[0] ~ W[n-2], 因为 W[n-1] 不需要训练)
    window_ic = {}  # {window_idx: screened_ic_df}
    window_species_ic = {}  # {window_idx: species_mp_ic_map}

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
            window_species_ic[idx] = {"SP_HUNTER": {}, "SP_BREAKOUT": {}, "SP_REVERSAL": {}, "SP_CITIZEN": {}}
            continue

        n_total_events = len(ic_df)
        screened = screen_events(ic_df)
        n_screened = len(screened)

        # 统计正 IC 事件数
        n_positive = len(ic_df.filter(pl.col("fused_ic") > 0))

        species_ic = build_walkforward_species_ic(screened)
        n_rev = len(species_ic.get("SP_REVERSAL", {}))
        n_cit = len(species_ic.get("SP_CITIZEN", {}))
        n_hun = len(species_ic.get("SP_HUNTER", {}))
        n_brk = len(species_ic.get("SP_BREAKOUT", {}))

        print(f"  总事件: {n_total_events}, 正IC: {n_positive}, 筛选后: {n_screened} ({elapsed:.1f}s)")
        print(f"  物种事件数: REVERSAL={n_rev} CITIZEN={n_cit} HUNTER={n_hun} BREAKOUT={n_brk}")

        window_ic[idx] = screened
        window_species_ic[idx] = species_ic

        del ic_df
        gc.collect()

    # Phase 2: walkforward 预测
    print("\n=== Phase 2: Walkforward 预测 ===")
    all_results = []

    for i, w in enumerate(windows):
        if i == 0:
            print(f"\n[Window {i}] {w['start']} ~ {w['end']} (跳过, 无前序训练窗口)")
            continue

        idx = w["idx"]
        s, e = w["start"], w["end"]
        train_idx = i - 1  # 用前一个窗口的 IC

        print(f"\n[Window {idx}] {s} ~ {e} (用 Window {train_idx} 的 IC 预测)")
        species_ic = window_species_ic.get(train_idx, {})
        n_rev = len(species_ic.get("SP_REVERSAL", {}))
        n_cit = len(species_ic.get("SP_CITIZEN", {}))
        print(f"  使用 IC: REVERSAL={n_rev} CITIZEN={n_cit}")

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

        # 逐日预测
        t0 = time.time()
        for j, td in enumerate(trading_days, 1):
            date_key = td.strftime("%Y%m%d")
            try:
                result = predict_acos21_mp(
                    date_key, n=20,
                    preloaded_df=chunk_df,
                    preloaded_events=chunk_events,
                    preloaded_mp=chunk_mp,
                    species_mp_ic_override=species_ic,
                )
                if result is not None and not result.is_empty():
                    all_results.append(result)
                    if j % 30 == 0 or j == len(trading_days):
                        elapsed = time.time() - t0
                        print(f"  [{j}/{len(trading_days)}] {date_key}: {len(result)} 行 ({elapsed:.0f}s)")
            except Exception as e:
                print(f"  [{j}/{len(trading_days)}] {date_key} 错误: {e}")
                continue

        del chunk_df, chunk_events, chunk_mp
        gc.collect()

    if not all_results:
        print("\n[Walkforward] 无结果")
        return pl.DataFrame()

    final = pl.concat(all_results, how="diagonal_relaxed")
    print(f"\n[Walkforward 完成] 总行数: {len(final)}, 交易日数: {final['date'].n_unique()}")

    # 保存
    final = final.sort(["date", "rank"])
    final.write_parquet(str(WF_OUTPUT_PATH))
    print(f"[Walkforward 保存] {WF_OUTPUT_PATH}")

    return final


# ============== 评估 ==============

def evaluate_walkforward(wf_result: pl.DataFrame) -> pl.DataFrame:
    """评估 walkforward 结果: 按窗口和整体统计 T+N 收益"""
    from sandbox.experiments.acos21_mp_compare import load_close_prices, compute_tn_returns

    start_date = date(2022, 7, 1)  # walkforward 预测从 W1 开始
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

    print(f"\n{'='*80}")
    print(f" Walkforward 评估: 按窗口 T+N 平均收益")
    print(f"{'='*80}")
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
    summary_df.write_parquet(str(WF_SUMMARY_PATH))
    print(f"\n  汇总保存至: {WF_SUMMARY_PATH}")

    return summary_df


# ============== 对比: Walkforward vs 全样本 IC vs 原版 ==============

def compare_with_full_sample(wf_result: pl.DataFrame):
    """对比 walkforward IC vs 全样本 IC vs 原版 acos21"""
    from sandbox.experiments.acos21_mp_compare import load_close_prices, compute_tn_returns

    print(f"\n{'='*80}")
    print(f" 对比: Walkforward IC vs 全样本 IC vs 原版 acos21")
    print(f"{'='*80}")

    # 加载对比数据
    sources = {
        "acos21_mp_wf (walkforward)": wf_result,
        "acos21_mp (全样本IC)": None,  # 稍后加载
        "acos21 (原版)": None,
        "vanguard": None,
        "range_v11": None,
    }

    # 加载全样本 acos21_mp
    if OUTPUT_PATH.exists():
        sources["acos21_mp (全样本IC)"] = pl.read_parquet(str(OUTPUT_PATH))
    else:
        del sources["acos21_mp (全样本IC)"]

    # 加载原版 acos21
    acos21_path = PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet"
    if acos21_path.exists():
        sources["acos21 (原版)"] = pl.read_parquet(str(acos21_path))
    else:
        del sources["acos21 (原版)"]

    # 加载 vanguard
    vang_path = OUTPUT_DIR / "vanguard_top20.parquet"
    if vang_path.exists():
        sources["vanguard"] = pl.read_parquet(str(vang_path))
    else:
        del sources["vanguard"]

    # 统一格式
    start_date = date(2022, 7, 1)
    end_date = date(2026, 7, 3)
    closes = load_close_prices(start_date, end_date)

    print(f"\n  {'物种':<28} {'T+1':>10} {'T+3':>10} {'T+5':>10} {'T+10':>10} {'胜率T+5':>10}")
    print(f"  {'-'*28} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for name, df in sources.items():
        if df is None or df.is_empty():
            continue

        # 统一格式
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

        line = f"  {name:<28}"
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

        # T+5 胜率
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
    print(f"\n{'='*80}")
    print(f" ACOS 2.1-MP Walkforward IC 回测 (2022-2026)")
    print(f" 消除前瞻偏差: 每个预测窗口用前一个窗口的 IC")
    print(f"{'='*80}")

    t0 = time.time()

    # 1. 运行 walkforward replay
    wf_result = run_walkforward_replay()

    if wf_result.is_empty():
        print("\n✗ 无 walkforward 结果")
        return

    elapsed = time.time() - t0
    print(f"\n[总耗时] {elapsed/60:.1f} 分钟")

    # 2. 评估
    summary = evaluate_walkforward(wf_result)

    # 3. 对比
    compare_with_full_sample(wf_result)

    print(f"\n{'='*80}")
    print(f" Walkforward 回测完成")
    print(f" 输出: {WF_OUTPUT_PATH}")
    print(f" 汇总: {WF_SUMMARY_PATH}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
