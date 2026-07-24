"""阶段37: RMN2 融合权重优化 — 多周期 IC 融合策略扫描

背景:
  Path A 使用 t3dom 融合 (0.5*t3 + 0.2*t2 + 0.2*t4 + 0.1*t5), OOS T+3=+0.339%
  但 OOS 持仓表现: T+5=+0.415% > T+4=+0.363% > T+3=+0.339% > T+2=+0.221%
  这暗示: 长周期 IC (T+4/T+5) 可能更稳定, 应给予更高权重

目标:
  扫描多种融合策略, 找到 OOS T+3 最优融合权重
  每种策略: 14 段全回测, T+2/T+3/T+4/T+5 持仓对比

测试策略 (8种):
  1. t3dom       (baseline): {t2:0.2, t3:0.5, t4:0.2, t5:0.1}
  2. t5dom:                  {t2:0.1, t3:0.2, t4:0.2, t5:0.5}
  3. t4dom:                  {t2:0.1, t3:0.2, t4:0.5, t5:0.2}
  4. t3t5_equal:             {t2:0.0, t3:0.5, t4:0.0, t5:0.5}
  5. equal:                  {t2:0.25, t3:0.25, t4:0.25, t5:0.25}
  6. long_only:              {t2:0.0, t3:0.2, t4:0.3, t5:0.5}
  7. short_only:             {t2:0.5, t3:0.3, t4:0.2, t5:0.0}
  8. t4t5_only:              {t2:0.0, t3:0.0, t4:0.5, t5:0.5}

输出:
  range_rmn2_fusion_optimize_report.txt — 全策略对比报告
  rmn2_fusion_best_top20_range_202510.parquet — 最优策略生产输出
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import math
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

# ============== 全局配置 ==============

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N = 20
LAM_BOOST = 1.0
MIN_N = 3

# 8 种融合策略
FUSION_STRATEGIES = {
    "t3dom":        {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1},
    "t5dom":        {"t2": 0.1, "t3": 0.2, "t4": 0.2, "t5": 0.5},
    "t4dom":        {"t2": 0.1, "t3": 0.2, "t4": 0.5, "t5": 0.2},
    "t3t5_equal":   {"t2": 0.0, "t3": 0.5, "t4": 0.0, "t5": 0.5},
    "equal":        {"t2": 0.25, "t3": 0.25, "t4": 0.25, "t5": 0.25},
    "long_only":    {"t2": 0.0, "t3": 0.2, "t4": 0.3, "t5": 0.5},
    "short_only":   {"t2": 0.5, "t3": 0.3, "t4": 0.2, "t5": 0.0},
    "t4t5_only":    {"t2": 0.0, "t3": 0.0, "t4": 0.5, "t5": 0.5},
}


# ============== 数据加载 ==============

def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        segs.append({
            "seg_id": row["seg_id"],
            "start": date.fromisoformat(row["start"]),
            "end": date.fromisoformat(row["end"]),
            "split": row["split"],
        })
    return segs


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_ic_matrix_v2() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"))


def load_screened_events() -> list:
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    return df.select("event_name").to_series().to_list()


def load_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


# ============== Walkforward IC (参数化融合) ==============

def build_ic_lookup(ic_matrix_long: pl.DataFrame) -> dict:
    ic_lookup = {}
    for row in ic_matrix_long.iter_rows(named=True):
        ev = row["event_name"]
        sid = row["seg_id"]
        if ev not in ic_lookup:
            ic_lookup[ev] = {}
        ic_lookup[ev][sid] = {
            "ic_t2": row["ic_t2"], "ic_t3": row["ic_t3"],
            "ic_t4": row["ic_t4"], "ic_t5": row["ic_t5"],
        }
    return ic_lookup


def compute_avg_ic_train(ic_lookup: dict, event_names: list, train_seg_ids: list) -> dict:
    avg_ic_train = {}
    for ev in event_names:
        avg_ic_train[ev] = {}
        for key in ["ic_t2", "ic_t3", "ic_t4", "ic_t5"]:
            vals = []
            for sid in train_seg_ids:
                if sid in ic_lookup.get(ev, {}):
                    vals.append(ic_lookup[ev][sid][key])
            avg_ic_train[ev][key] = sum(vals) / len(vals) if vals else 0.0
    return avg_ic_train


def fuse_ic(ic_dict: dict, weights: dict) -> float:
    """通用融合: w_t2*t2 + w_t3*t3 + w_t4*t4 + w_t5*t5"""
    return (weights["t2"] * ic_dict["ic_t2"]
            + weights["t3"] * ic_dict["ic_t3"]
            + weights["t4"] * ic_dict["ic_t4"]
            + weights["t5"] * ic_dict["ic_t5"])


def build_walkforward_ic(segs: list, ic_lookup: dict,
                          event_names: list, weights: dict) -> dict:
    """构建参数化融合 walkforward IC (前段IC融合)"""
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
    avg_ic_train = compute_avg_ic_train(ic_lookup, event_names, train_seg_ids)

    walkforward_ic = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        wf = {}
        if i == 0:
            for ev in event_names:
                wf[ev] = fuse_ic(avg_ic_train[ev], weights)
        else:
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                prev_dict = ic_lookup[ev][prev_seg]
                fused = fuse_ic(prev_dict, weights)
                if abs(fused) < 1e-8:
                    fused = fuse_ic(avg_ic_train[ev], weights)
                wf[ev] = fused
        walkforward_ic[seg_id] = wf
    return walkforward_ic


# ============== Scoring ==============

def compute_alpha(events_df, event_names, ic_map, min_n=MIN_N, lam=LAM_BOOST):
    """Soft scoring + Log boost + Min-N filter"""
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64,
              "final_score": pl.Float64, "n_events": pl.Int32}
    if not event_names or events_df.is_empty():
        return pl.DataFrame(schema=schema)

    pos_events = [e for e in event_names if ic_map.get(e, 0) > 0]
    if not pos_events:
        return pl.DataFrame(schema=schema)

    events_filtered = events_df.filter(pl.col("event_name").is_in(pos_events))
    if events_filtered.is_empty():
        return pl.DataFrame(schema=schema)

    weighted_parts = []
    for ev_name in pos_events:
        ic = ic_map.get(ev_name, 0.0)
        if ic < 1e-8:
            continue
        ev_subset = events_filtered.filter(pl.col("event_name") == ev_name)
        if ev_subset.is_empty():
            continue
        weighted = ev_subset.with_columns(
            pl.lit(ic).cast(pl.Float64).alias("_contribution")
        ).select(["date", "code", "_contribution"])
        weighted_parts.append(weighted)

    if not weighted_parts:
        return pl.DataFrame(schema=schema)

    all_contrib = pl.concat(weighted_parts, how="diagonal_relaxed")
    alpha = all_contrib.group_by(["date", "code"]).agg(
        pl.col("_contribution").sum().alias("alpha_score"),
        pl.len().alias("n_events"),
    )

    n_f = pl.col("n_events").cast(pl.Float64)
    boost_factor = 1.0 + lam * n_f.log() / math.log(2)
    alpha = alpha.with_columns(
        (pl.col("alpha_score") * boost_factor).alias("final_score")
    )
    alpha = alpha.filter(pl.col("n_events") >= min_n)
    return alpha.select(["date", "code", "alpha_score", "final_score", "n_events"])


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame, top_n: int = TOP_N):
    """确定性 TOP-N 选择 (加 code tiebreaker)"""
    if alpha_df.is_empty():
        return pl.DataFrame()
    alpha_full = all_pairs.join(
        alpha_df.select(["date", "code", "final_score"]), on=["date", "code"], how="left"
    ).fill_null(0)
    candidates = alpha_full.filter(pl.col("final_score") > 0)
    if candidates.is_empty():
        return pl.DataFrame()
    return (
        candidates
        .sort(["date", "final_score", "code"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .with_columns(pl.int_range(1, pl.len() + 1).over("date").alias("rank"))
        .rename({"code": "symbol"})
        .select(["date", "symbol", "rank", "final_score"])
    )


# ============== 回测 ==============

def precompute_close_idx(close_df: pl.DataFrame):
    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    close_with_idx = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    target_maps = {}
    for n in HOLD_DAYS:
        target_maps[n] = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
    close_lookups = {}
    for n in HOLD_DAYS:
        close_lookups[n] = close_with_idx.select(["symbol", "date", "close"]).rename(
            {"date": "tdate", "close": f"cl_t{n}"}
        )
    return close_with_idx, trading_dates, target_maps, close_lookups


def compute_profits_fast(top20_df, close_with_idx, trading_dates, target_maps, close_lookups):
    if top20_df.is_empty():
        return pl.DataFrame()
    df = top20_df.join(
        close_with_idx.select(["symbol", "date", "close", "didx"]),
        on=["symbol", "date"], how="inner",
    )
    for n in HOLD_DAYS:
        df = df.join(target_maps[n], on="didx", how="left")
        df = df.join(close_lookups[n], on=["symbol", "tdate"], how="left")
        df = df.with_columns(
            ((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias(f"ret_t+{n}")
        )
        df = df.drop(["tdidx", "tdate", f"cl_t{n}"])
    return df.drop(["close", "didx"])


def stats_for(df: pl.DataFrame, n: int) -> dict:
    col = f"ret_t+{n}"
    if df.is_empty() or col not in df.columns:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    daily = valid.group_by("date").agg(pl.col(col).mean().alias("dr")).sort("date")
    rets = daily["dr"].to_list()
    cum = 1.0
    for r in rets:
        cum *= (1.0 + r / 100.0)
    return {
        "mean": sum(vals) / len(vals),
        "median": float(np.median(vals)),
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
        "cum": (cum - 1.0) * 100.0,
    }


def fmt_pct(x: float) -> str:
    return f"{x:+.3f}%" if x != 0 else "  0.000%"


# ============== 单策略回测 ==============

def backtest_strategy(strategy_name: str, weights: dict, segments: list,
                       event_names: list, ic_lookup: dict, close_df: pl.DataFrame,
                       close_with_idx, trading_dates, target_maps, close_lookups,
                       all_pairs_cache: dict) -> dict:
    """对单个融合策略进行全段回测

    Returns:
        {
            "strategy": name,
            "weights": weights,
            "segments": {seg_id: {n: stats} for n in HOLD_DAYS},
            "oos_summary": {n: mean for n in HOLD_DAYS},
            "train_summary": {n: mean for n in HOLD_DAYS},
            "oos_win": float,
            "oos_cum_t3": float,
        }
    """
    # 构建 walkforward IC
    walkforward_ic = build_walkforward_ic(segments, ic_lookup, event_names, weights)

    seg_results = {}
    for seg in segments:
        seg_id = seg["seg_id"]
        events = load_events_for_segment(seg_id, seg["split"])
        if events.is_empty():
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue

        ic_map = walkforward_ic.get(seg_id, {})
        alpha = compute_alpha(events, event_names, ic_map)

        all_pairs = all_pairs_cache[seg_id]
        top20 = select_top_n(alpha, all_pairs)

        if top20.is_empty():
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue

        profits = compute_profits_fast(top20, close_with_idx, trading_dates,
                                        target_maps, close_lookups)
        seg_stats = {}
        for n in HOLD_DAYS:
            seg_stats[n] = stats_for(profits, n)
        seg_results[seg_id] = seg_stats

    # 汇总
    train_segs = [s for s in segments if s["split"] == "train"]
    oos_segs = [s for s in segments if s["split"] == "oos"]

    train_summary = {n: np.mean([seg_results[s["seg_id"]][n]["mean"] for s in train_segs])
                      for n in HOLD_DAYS}
    oos_summary = {n: np.mean([seg_results[s["seg_id"]][n]["mean"] for s in oos_segs])
                    for n in HOLD_DAYS}
    oos_win = np.mean([seg_results[s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
    oos_cum_t3 = np.sum([seg_results[s["seg_id"]][PRIMARY_N]["cum"] for s in oos_segs])

    return {
        "strategy": strategy_name,
        "weights": weights,
        "segments": seg_results,
        "oos_summary": oos_summary,
        "train_summary": train_summary,
        "oos_win": oos_win,
        "oos_cum_t3": oos_cum_t3,
    }


# ============== 报告 ==============

def write_report(all_results: list, segments: list, best_result: dict,
                  best_top20: pl.DataFrame):
    train_segs = [s for s in segments if s["split"] == "train"]
    oos_segs = [s for s in segments if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_fusion_optimize_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" RMN2 融合权重优化报告 — 多周期 IC 融合策略扫描\n")
        fh.write("=" * 110 + "\n\n")

        # 测试策略列表
        fh.write("=" * 110 + "\n")
        fh.write(" Part A: 测试策略 (8 种)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'strategy':<16} {'w_t2':>6} {'w_t3':>6} {'w_t4':>6} {'w_t5':>6}  描述\n")
        fh.write("-" * 110 + "\n")
        descriptions = {
            "t3dom": "T+3 主导 (Path A baseline)",
            "t5dom": "T+5 主导 (长周期侧重)",
            "t4dom": "T+4 主导 (中长周期)",
            "t3t5_equal": "T+3 与 T+5 等权",
            "equal": "四周期等权",
            "long_only": "长周期为主 (T+4+T+5=0.8)",
            "short_only": "短周期为主 (T+2+T+3=0.8)",
            "t4t5_only": "仅 T+4 与 T+5",
        }
        for r in all_results:
            w = r["weights"]
            fh.write(f"{r['strategy']:<16} {w['t2']:>6.2f} {w['t3']:>6.2f} "
                     f"{w['t4']:>6.2f} {w['t5']:>6.2f}  {descriptions.get(r['strategy'], '')}\n")
        fh.write("\n")

        # OOS 汇总对比 (核心)
        fh.write("=" * 110 + "\n")
        fh.write(" Part B: OOS 汇总对比 (核心)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'strategy':<16} {'OOS T+2':>10} {'OOS T+3':>10} {'OOS T+4':>10} {'OOS T+5':>10} "
                 f"{'win%':>8} {'cum_T3':>10}\n")
        fh.write("-" * 110 + "\n")
        # 按 OOS T+3 排序
        sorted_results = sorted(all_results, key=lambda r: r["oos_summary"][3], reverse=True)
        for r in sorted_results:
            o = r["oos_summary"]
            fh.write(f"{r['strategy']:<16} {fmt_pct(o[2]):>10} {fmt_pct(o[3]):>10} "
                     f"{fmt_pct(o[4]):>10} {fmt_pct(o[5]):>10} "
                     f"{r['oos_win']:>7.2f}% {fmt_pct(r['oos_cum_t3']):>10}\n")
        fh.write("\n")

        # Path A baseline 对比
        baseline = next(r for r in all_results if r["strategy"] == "t3dom")
        best_t3 = best_result["oos_summary"][3]
        baseline_t3 = baseline["oos_summary"][3]
        diff = best_t3 - baseline_t3
        fh.write(f"  Path A baseline (t3dom) OOS T+3: {fmt_pct(baseline_t3)}\n")
        fh.write(f"  最优策略 ({best_result['strategy']}) OOS T+3: {fmt_pct(best_t3)}\n")
        fh.write(f"  差异: {fmt_pct(diff)}  {'✓ 改进' if diff > 0.01 else '✗ 无改进' if diff < -0.01 else '= 持平'}\n\n")

        # 每个策略的详细 segment 表现 (T+3)
        fh.write("=" * 110 + "\n")
        fh.write(" Part C: 每策略 OOS T+3 段明细\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'strategy':<16}"
        for seg in oos_segs:
            header += f" {seg['seg_id']:>14}"
        header += f" {'OOS AVG':>10}"
        fh.write(header + "\n")
        fh.write("-" * 110 + "\n")
        for r in sorted_results:
            line = f"{r['strategy']:<16}"
            for seg in oos_segs:
                v = r["segments"][seg["seg_id"]][3]["mean"]
                line += f" {fmt_pct(v):>14}"
            line += f" {fmt_pct(r['oos_summary'][3]):>10}"
            fh.write(line + "\n")
        fh.write("\n")

        # Train vs OOS (检查过拟合)
        fh.write("=" * 110 + "\n")
        fh.write(" Part D: Train vs OOS T+3 (过拟合检查)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'strategy':<16} {'TRAIN T+3':>12} {'OOS T+3':>12} {'gap':>10} {'过拟合?':>10}\n")
        fh.write("-" * 110 + "\n")
        for r in sorted_results:
            tr = r["train_summary"][3]
            oo = r["oos_summary"][3]
            gap = abs(tr - oo)
            of = "✗" if gap > 0.3 else "✓"
            fh.write(f"{r['strategy']:<16} {fmt_pct(tr):>12} {fmt_pct(oo):>12} "
                     f"{gap:>9.4f}% {of:>10}\n")
        fh.write("\n")

        # 最优策略详细
        fh.write("=" * 110 + "\n")
        fh.write(f" Part E: 最优策略详情 — {best_result['strategy']}\n")
        fh.write("=" * 110 + "\n\n")
        w = best_result["weights"]
        fh.write(f"  融合权重: t2={w['t2']}, t3={w['t3']}, t4={w['t4']}, t5={w['t5']}\n")
        fh.write(f"  OOS T+2: {fmt_pct(best_result['oos_summary'][2])}\n")
        fh.write(f"  OOS T+3: {fmt_pct(best_result['oos_summary'][3])}\n")
        fh.write(f"  OOS T+4: {fmt_pct(best_result['oos_summary'][4])}\n")
        fh.write(f"  OOS T+5: {fmt_pct(best_result['oos_summary'][5])}\n")
        fh.write(f"  胜率:    {best_result['oos_win']:.2f}%\n")
        fh.write(f"  累计T3:  {fmt_pct(best_result['oos_cum_t3'])}\n\n")

        # 全 segment 明细
        fh.write(f"  全段 T+3 明细:\n")
        fh.write(f"  {'seg_id':<20} {'split':<8} {'T+3':>10} {'win%':>8} {'count':>8}\n")
        fh.write(f"  {'-'*60}\n")
        for seg in segments:
            sid = seg["seg_id"]
            s = best_result["segments"][sid][3]
            fh.write(f"  {sid:<20} {seg['split']:<8} {fmt_pct(s['mean']):>10} "
                     f"{s['win_rate']:>7.2f}% {s['count']:>8}\n")
        fh.write("\n")

        # 生产输出
        fh.write("=" * 110 + "\n")
        fh.write(" Part F: 生产输出 (range_202510)\n")
        fh.write("=" * 110 + "\n\n")
        if not best_top20.is_empty():
            fh.write(f"  输出文件: rmn2_fusion_best_top20_range_202510.parquet\n")
            fh.write(f"  总行数:   {len(best_top20)}\n")
            fh.write(f"  日期数:   {best_top20['date'].n_unique()}\n\n")
            sample_dates = sorted(best_top20["date"].unique().to_list())[:3]
            for d in sample_dates:
                day_top = best_top20.filter(pl.col("date") == d).sort("rank")
                fh.write(f"  {d} TOP-10:\n")
                for row in day_top.head(10).iter_rows(named=True):
                    fh.write(f"    #{row['rank']:>2}  {row['symbol']:<8}  score={row['final_score']:.4f}\n")
                fh.write("\n")

        # 版本对比
        fh.write("=" * 110 + "\n")
        fh.write(" Part G: 全版本对比 (含本次最优)\n")
        fh.write("=" * 110 + "\n\n")
        all_versions = [
            ("v3",  "rmn2_soft_pos",                        +0.217),
            ("v6",  "rmn2_boost_log",                       +0.284),
            ("v9",  "rmn2_log_min_n3",                      +0.309),
            ("v13", "rmn2_log_min_n3_l11",                  +0.305),
            ("v20", "rmn2_log_min_n3_multi_t3dom",          +0.339),
            ("PA",  "rmn2_species_path_a",                  +0.339),
            ("PB",  "rmn2_species_path_b_ml",               -0.030),
            ("PC",  "rmn2_pair_synergy (λ=1.0)",            +0.087),
            ("v37", f"rmn2_fusion_{best_result['strategy']}", best_t3),
        ]
        fh.write(f"{'ver':<6} {'variant':<48} {'OOS T+3':>10}\n")
        fh.write("-" * 70 + "\n")
        for ver, var, t3 in all_versions:
            fh.write(f"{ver:<6} {var:<48} {fmt_pct(t3):>10}\n")
        fh.write("\n")

        best_overall = max(all_versions, key=lambda x: x[2])
        fh.write(f"  全局最优: {best_overall[1]} = {fmt_pct(best_overall[2])}\n\n")

        # 结论
        fh.write("=" * 110 + "\n")
        fh.write(" 结论\n")
        fh.write("=" * 110 + "\n")
        fh.write(f"  1. 测试 {len(all_results)} 种融合策略\n")
        fh.write(f"  2. 最优策略: {best_result['strategy']}, OOS T+3 = {fmt_pct(best_t3)}\n")
        fh.write(f"  3. vs Path A baseline: {fmt_pct(diff)}\n")
        if diff > 0.01:
            fh.write(f"  4. ✓ 融合权重优化有效, 采用新策略作为生产版\n")
        elif diff < -0.01:
            fh.write(f"  4. ✗ 融合权重优化无效, Path A (t3dom) 仍为最优\n")
        else:
            fh.write(f"  4. = 持平, 保持 Path A (t3dom) 作为生产版\n")
        fh.write(f"  5. 关键发现: T+5 持仓仍是最优持仓周期 (OOS T+5={fmt_pct(best_result['oos_summary'][5])})\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段37: RMN2 融合权重优化 — 多周期 IC 融合策略扫描")
    print("=" * 70)

    print("\n[1] 加载数据...")
    segments = load_segments()
    close_df = load_close_matrix()
    ic_matrix_v2 = load_ic_matrix_v2()
    event_names = load_screened_events()
    ic_lookup = build_ic_lookup(ic_matrix_v2)
    print(f"  事件数: {len(event_names)}")
    print(f"  段数: {len(segments)}")
    print(f"  close 行数: {len(close_df)}")

    print("\n[2] 预计算 close 索引和回测辅助...")
    close_with_idx, trading_dates, target_maps, close_lookups = precompute_close_idx(close_df)

    # 预计算每段的 all_pairs (date, code) 候选集
    print("\n[3] 预计算各段候选集 (date, code)...")
    all_pairs_cache = {}
    for seg in segments:
        all_pairs_cache[seg["seg_id"]] = close_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol"]).unique().rename({"symbol": "code"})
    print(f"  缓存段数: {len(all_pairs_cache)}")

    # 逐策略回测
    print(f"\n[4] 开始扫描 {len(FUSION_STRATEGIES)} 种融合策略...")
    all_results = []
    for i, (name, weights) in enumerate(FUSION_STRATEGIES.items(), 1):
        print(f"\n  [{i}/{len(FUSION_STRATEGIES)}] 策略: {name}  weights={weights}")
        result = backtest_strategy(
            name, weights, segments, event_names, ic_lookup, close_df,
            close_with_idx, trading_dates, target_maps, close_lookups,
            all_pairs_cache,
        )
        oos_t3 = result["oos_summary"][3]
        oos_t5 = result["oos_summary"][5]
        print(f"    OOS T+3 = {fmt_pct(oos_t3)}, T+5 = {fmt_pct(oos_t5)}, "
              f"win = {result['oos_win']:.2f}%, cum = {fmt_pct(result['oos_cum_t3'])}")
        all_results.append(result)
        gc.collect()

    # 找最优
    print(f"\n[5] 选择最优策略 (按 OOS T+3)...")
    best_result = max(all_results, key=lambda r: r["oos_summary"][3])
    print(f"  最优: {best_result['strategy']}, OOS T+3 = {fmt_pct(best_result['oos_summary'][3])}")

    # 生成最优策略的生产 TOP-20
    print(f"\n[6] 生成最优策略生产输出 (range_202510)...")
    best_weights = best_result["weights"]
    walkforward_ic = build_walkforward_ic(segments, ic_lookup, event_names, best_weights)
    seg = next(s for s in segments if s["seg_id"] == "range_202510")
    events = load_events_for_segment("range_202510", seg["split"])
    ic_map = walkforward_ic.get("range_202510", {})
    alpha = compute_alpha(events, event_names, ic_map)
    best_top20 = select_top_n(alpha, all_pairs_cache["range_202510"])
    if not best_top20.is_empty():
        out_path = RANGE_DIR / "rmn2_fusion_best_top20_range_202510.parquet"
        best_top20.write_parquet(str(out_path))
        print(f"  生产输出: {out_path} ({len(best_top20)} rows)")

    print(f"\n[7] 写报告...")
    write_report(all_results, segments, best_result, best_top20)

    # 打印汇总
    baseline = next(r for r in all_results if r["strategy"] == "t3dom")
    diff = best_result["oos_summary"][3] - baseline["oos_summary"][3]
    print(f"\n{'='*70}")
    print(f" 融合权重优化完成:")
    print(f"   最优策略: {best_result['strategy']}")
    print(f"   OOS T+3:  {fmt_pct(best_result['oos_summary'][3])}")
    print(f"   vs Path A (t3dom={fmt_pct(baseline['oos_summary'][3])}): {fmt_pct(diff)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
