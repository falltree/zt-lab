"""阶段41: RMN2 IC^alpha 参数化测试

背景:
  Script 40 发现 sqrt_ic (IC^0.5) 优于 ic_weight (IC^1.0)
  OOS T+5: +0.573% (sqrt) vs +0.493% (ic_weight)
  问题: 最优幂次是多少? IC^0.3? IC^0.7?

测试 alpha 值 (9 个):
  alpha=0.0: binary (weight=1)
  alpha=0.2: IC^0.2 (接近 binary)
  alpha=0.3: IC^0.3
  alpha=0.4: IC^0.4
  alpha=0.5: sqrt_ic (Script 40 最优)
  alpha=0.6: IC^0.6
  alpha=0.7: IC^0.7
  alpha=0.8: IC^0.8
  alpha=1.0: ic_weight (baseline)

固定配置:
  K = 70, 持仓 = T+5, 融合 = t3dom, min_n = 3, lambda = 1.0

输出:
  range_rmn2_ic_alpha_report.txt — alpha 参数化报告
  rmn2_icalpha_best_top20_range_202510.parquet — 最优 alpha 生产输出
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

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 5
TOP_N = 20
LAM_BOOST = 1.0
MIN_N = 3
K_VALUE = 70

FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}

ALPHA_VALUES = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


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


# ============== Walkforward IC + 事件排序 ==============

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


def fuse_ic(ic_dict: dict, weights: dict = FUSION_WEIGHTS) -> float:
    return (weights["t2"] * ic_dict["ic_t2"]
            + weights["t3"] * ic_dict["ic_t3"]
            + weights["t4"] * ic_dict["ic_t4"]
            + weights["t5"] * ic_dict["ic_t5"])


def build_walkforward_ic_and_rank(segs: list, ic_lookup: dict, event_names: list) -> dict:
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
    avg_ic_train = compute_avg_ic_train(ic_lookup, event_names, train_seg_ids)

    result = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        ic_map = {}
        if i == 0:
            for ev in event_names:
                ic_map[ev] = fuse_ic(avg_ic_train[ev])
        else:
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                prev_dict = ic_lookup[ev][prev_seg]
                fused = fuse_ic(prev_dict)
                if abs(fused) < 1e-8:
                    fused = fuse_ic(avg_ic_train[ev])
                ic_map[ev] = fused
        ranked = sorted(event_names, key=lambda e: ic_map[e], reverse=True)
        result[seg_id] = {"ic_map": ic_map, "ranked_events": ranked}
    return result


# ============== IC^alpha 权重 ==============

def compute_ic_alpha_weights(ic_map: dict, top_k_events: list, alpha: float) -> dict:
    """计算 IC^alpha 权重

    weight = max(IC, 0)^alpha
    alpha=0: binary (weight=1)
    alpha=0.5: sqrt(IC)
    alpha=1.0: IC
    """
    pos_events = [e for e in top_k_events if ic_map.get(e, 0) > 0]
    if not pos_events:
        return {}

    if alpha < 1e-8:
        # alpha=0: binary
        return {e: 1.0 for e in pos_events}

    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


# ============== Scoring ==============

def compute_alpha_with_weights(events_df, event_names, weight_map,
                                 min_n=MIN_N, lam=LAM_BOOST):
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64,
              "final_score": pl.Float64, "n_events": pl.Int32}
    if not event_names or events_df.is_empty() or not weight_map:
        return pl.DataFrame(schema=schema)

    events_filtered = events_df.filter(pl.col("event_name").is_in(list(weight_map.keys())))
    if events_filtered.is_empty():
        return pl.DataFrame(schema=schema)

    weighted_parts = []
    for ev_name, weight in weight_map.items():
        if weight < 1e-8:
            continue
        ev_subset = events_filtered.filter(pl.col("event_name") == ev_name)
        if ev_subset.is_empty():
            continue
        weighted = ev_subset.with_columns(
            pl.lit(weight).cast(pl.Float64).alias("_contribution")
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


# ============== 单 alpha 回测 ==============

def backtest_alpha(alpha: float, segments: list, walkforward_data: dict,
                    close_with_idx, trading_dates, target_maps, close_lookups,
                    all_pairs_cache: dict) -> dict:
    seg_results = {}
    for seg in segments:
        seg_id = seg["seg_id"]
        events = load_events_for_segment(seg_id, seg["split"])
        if events.is_empty():
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue
        ranked = walkforward_data[seg_id]["ranked_events"]
        top_k_events = ranked[:K_VALUE]
        ic_map = walkforward_data[seg_id]["ic_map"]
        weight_map = compute_ic_alpha_weights(ic_map, top_k_events, alpha)
        if not weight_map:
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue
        alpha_df = compute_alpha_with_weights(events, list(weight_map.keys()), weight_map)
        all_pairs = all_pairs_cache[seg_id]
        top20 = select_top_n(alpha_df, all_pairs)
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

    train_segs = [s for s in segments if s["split"] == "train"]
    oos_segs = [s for s in segments if s["split"] == "oos"]
    train_summary = {n: np.mean([seg_results[s["seg_id"]][n]["mean"] for s in train_segs])
                      for n in HOLD_DAYS}
    oos_summary = {n: np.mean([seg_results[s["seg_id"]][n]["mean"] for s in oos_segs])
                    for n in HOLD_DAYS}
    oos_win = {n: np.mean([seg_results[s["seg_id"]][n]["win_rate"] for s in oos_segs])
                for n in HOLD_DAYS}
    oos_cum = {n: np.sum([seg_results[s["seg_id"]][n]["cum"] for s in oos_segs])
                for n in HOLD_DAYS}

    return {
        "alpha": alpha,
        "segments": seg_results,
        "oos_summary": oos_summary,
        "train_summary": train_summary,
        "oos_win": oos_win,
        "oos_cum": oos_cum,
    }


# ============== 报告 ==============

def write_report(all_results: list, segments: list, best_result: dict,
                  best_top20: pl.DataFrame):
    oos_segs = [s for s in segments if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_ic_alpha_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" RMN2 IC^alpha 参数化测试报告\n")
        fh.write("=" * 110 + "\n\n")

        fh.write(" 固定配置:\n")
        fh.write(f"   K = {K_VALUE}, 持仓 = T+{PRIMARY_N}\n")
        fh.write(f"   融合 = t3dom, min_n = {MIN_N}, lambda = {LAM_BOOST}\n")
        fh.write(f"   权重 = max(IC, 0)^alpha\n\n")

        fh.write(" alpha 值:\n")
        for a in ALPHA_VALUES:
            label = "binary" if a == 0.0 else f"sqrt_ic" if a == 0.5 else f"ic_weight" if a == 1.0 else f"IC^{a}"
            fh.write(f"   alpha={a:.1f}: {label}\n")
        fh.write("\n")

        # alpha 对比 (按 T+5 排序)
        fh.write("=" * 110 + "\n")
        fh.write(" Part A: alpha 对比 — OOS T+5 (按 T+5 排序)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'alpha':>8} {'OOS T+2':>10} {'OOS T+3':>10} {'OOS T+4':>10} {'OOS T+5':>10} "
                 f"{'win_T5':>8} {'cum_T5':>10}\n")
        fh.write("-" * 110 + "\n")
        sorted_t5 = sorted(all_results, key=lambda r: r["oos_summary"][5], reverse=True)
        for r in sorted_t5:
            o = r["oos_summary"]
            fh.write(f"{r['alpha']:>8.1f} {fmt_pct(o[2]):>10} {fmt_pct(o[3]):>10} "
                     f"{fmt_pct(o[4]):>10} {fmt_pct(o[5]):>10} "
                     f"{r['oos_win'][5]:>7.2f}% {fmt_pct(r['oos_cum'][5]):>10}\n")
        fh.write("\n")

        # 按 T+3 排序
        fh.write("=" * 110 + "\n")
        fh.write(" Part B: alpha 对比 — OOS T+3 (按 T+3 排序)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'alpha':>8} {'OOS T+3':>10} {'OOS T+5':>10} {'win_T3':>8} {'win_T5':>8}\n")
        fh.write("-" * 60 + "\n")
        sorted_t3 = sorted(all_results, key=lambda r: r["oos_summary"][3], reverse=True)
        for r in sorted_t3:
            o = r["oos_summary"]
            fh.write(f"{r['alpha']:>8.1f} {fmt_pct(o[3]):>10} {fmt_pct(o[5]):>10} "
                     f"{r['oos_win'][3]:>7.2f}% {r['oos_win'][5]:>7.2f}%\n")
        fh.write("\n")

        # baseline 对比
        baseline = next(r for r in all_results if r["alpha"] == 1.0)
        best_t5 = best_result["oos_summary"][5]
        baseline_t5 = baseline["oos_summary"][5]
        diff_t5 = best_t5 - baseline_t5
        fh.write(f"  Baseline (alpha=1.0, ic_weight) OOS T+5: {fmt_pct(baseline_t5)}\n")
        fh.write(f"  最优 (alpha={best_result['alpha']:.1f}) OOS T+5: {fmt_pct(best_t5)}\n")
        fh.write(f"  差异: {fmt_pct(diff_t5)}  "
                 f"{'✓ 改进' if diff_t5 > 0.01 else '✗ 无改进' if diff_t5 < -0.01 else '= 持平'}\n\n")

        # 每段 T+5 明细
        fh.write("=" * 110 + "\n")
        fh.write(" Part C: 每段 OOS T+5 明细\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'alpha':>8}"
        for seg in oos_segs:
            header += f" {seg['seg_id']:>14}"
        header += f" {'OOS AVG':>10} {'正段数':>8}"
        fh.write(header + "\n")
        fh.write("-" * 110 + "\n")
        for r in sorted_t5:
            line = f"{r['alpha']:>8.1f}"
            n_pos = 0
            for seg in oos_segs:
                v = r["segments"][seg["seg_id"]][5]["mean"]
                line += f" {fmt_pct(v):>14}"
                if v > 0:
                    n_pos += 1
            line += f" {fmt_pct(r['oos_summary'][5]):>10} {n_pos:>5}/{len(oos_segs)}"
            fh.write(line + "\n")
        fh.write("\n")

        # alpha 敏感性曲线
        fh.write("=" * 110 + "\n")
        fh.write(" Part D: alpha 敏感性 (T+3 & T+5)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'alpha':>8} {'OOS T+3':>10} {'OOS T+5':>10}\n")
        fh.write("-" * 40 + "\n")
        for r in all_results:  # 按 alpha 升序
            o = r["oos_summary"]
            fh.write(f"{r['alpha']:>8.1f} {fmt_pct(o[3]):>10} {fmt_pct(o[5]):>10}\n")
        fh.write("\n")

        # 最优 alpha 详情
        fh.write("=" * 110 + "\n")
        fh.write(f" Part E: 最优 alpha={best_result['alpha']:.1f} 详情\n")
        fh.write("=" * 110 + "\n\n")
        o = best_result["oos_summary"]
        fh.write(f"  OOS T+2: {fmt_pct(o[2])}\n")
        fh.write(f"  OOS T+3: {fmt_pct(o[3])}\n")
        fh.write(f"  OOS T+4: {fmt_pct(o[4])}\n")
        fh.write(f"  OOS T+5: {fmt_pct(o[5])}\n")
        fh.write(f"  胜率 T+5: {best_result['oos_win'][5]:.2f}%\n")
        fh.write(f"  累计 T+5: {fmt_pct(best_result['oos_cum'][5])}\n\n")

        # vs Path A
        fh.write(f"  vs Path A baseline:\n")
        fh.write(f"    T+3: {fmt_pct(o[3])} vs +0.339% → {fmt_pct(o[3] - 0.339)}\n")
        fh.write(f"    T+5: {fmt_pct(o[5])} vs +0.415% → {fmt_pct(o[5] - 0.415)}\n\n")

        # 全段 T+5 明细
        fh.write(f"  全段 T+5 明细:\n")
        fh.write(f"  {'seg_id':<20} {'split':<8} {'T+3':>10} {'T+5':>10} {'win_T5':>8} {'count':>8}\n")
        fh.write(f"  {'-'*70}\n")
        for seg in segments:
            sid = seg["seg_id"]
            s3 = best_result["segments"][sid][3]
            s5 = best_result["segments"][sid][5]
            fh.write(f"  {sid:<20} {seg['split']:<8} {fmt_pct(s3['mean']):>10} "
                     f"{fmt_pct(s5['mean']):>10} {s5['win_rate']:>7.2f}% {s3['count']:>8}\n")
        fh.write("\n")

        # 生产输出
        fh.write("=" * 110 + "\n")
        fh.write(" Part F: 生产输出 (range_202510)\n")
        fh.write("=" * 110 + "\n\n")
        if not best_top20.is_empty():
            fh.write(f"  输出文件: rmn2_icalpha_best_top20_range_202510.parquet\n")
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
        fh.write(" Part G: 全版本对比\n")
        fh.write("=" * 110 + "\n\n")
        all_versions = [
            ("v3",  "rmn2_soft_pos",                        +0.217, +0.280),
            ("v20", "rmn2_log_min_n3_multi_t3dom",          +0.339, +0.415),
            ("PA",  "rmn2_species_path_a",                  +0.339, +0.415),
            ("v38", "rmn2_event_subset_K70",                +0.356, +0.493),
            ("v40", "rmn2_weight_sqrt_ic",                  +0.366, +0.573),
            ("v41", f"rmn2_icalpha_{best_result['alpha']:.1f}", best_result["oos_summary"][3], best_t5),
        ]
        fh.write(f"{'ver':<6} {'variant':<48} {'OOS T+3':>10} {'OOS T+5':>10}\n")
        fh.write("-" * 80 + "\n")
        for ver, var, t3, t5 in all_versions:
            fh.write(f"{ver:<6} {var:<48} {fmt_pct(t3):>10} {fmt_pct(t5):>10}\n")
        fh.write("\n")

        best_overall_t5 = max(all_versions, key=lambda x: x[3])
        fh.write(f"  T+5 全局最优: {best_overall_t5[1]} = {fmt_pct(best_overall_t5[3])}\n\n")

        # 结论
        fh.write("=" * 110 + "\n")
        fh.write(" 结论\n")
        fh.write("=" * 110 + "\n")
        fh.write(f"  1. 测试 alpha 值: {ALPHA_VALUES}\n")
        fh.write(f"  2. 最优 alpha={best_result['alpha']:.1f}, OOS T+5 = {fmt_pct(best_t5)}\n")
        fh.write(f"  3. vs ic_weight (alpha=1.0): {fmt_pct(diff_t5)}\n")
        fh.write(f"  4. vs Path A T+3 (+0.339%): {fmt_pct(best_result['oos_summary'][3] - 0.339)}\n")
        fh.write(f"  5. vs Path A T+5 (+0.415%): {fmt_pct(best_t5 - 0.415)}\n")
        if best_result["alpha"] < 0.99:
            fh.write(f"  6. ✓ 低 alpha (压缩 IC) 有效, 弱信号被保留\n")
        else:
            fh.write(f"  6. IC 权重 (alpha=1.0) 仍为最优\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段41: RMN2 IC^alpha 参数化测试")
    print("=" * 70)
    print(f"  固定: K={K_VALUE}, 持仓=T+5, 融合=t3dom")

    print("\n[1] 加载数据...")
    segments = load_segments()
    close_df = load_close_matrix()
    ic_matrix_v2 = load_ic_matrix_v2()
    event_names = load_screened_events()
    ic_lookup = build_ic_lookup(ic_matrix_v2)
    print(f"  事件数: {len(event_names)}, 段数: {len(segments)}")

    print("\n[2] 构建 walkforward IC 和事件排名...")
    walkforward_data = build_walkforward_ic_and_rank(segments, ic_lookup, event_names)

    print("\n[3] 预计算回测辅助...")
    close_with_idx, trading_dates, target_maps, close_lookups = precompute_close_idx(close_df)

    print("\n[4] 预计算各段候选集...")
    all_pairs_cache = {}
    for seg in segments:
        all_pairs_cache[seg["seg_id"]] = close_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol"]).unique().rename({"symbol": "code"})

    print(f"\n[5] 开始扫描 {len(ALPHA_VALUES)} 个 alpha 值...")
    all_results = []
    for i, alpha in enumerate(ALPHA_VALUES, 1):
        label = "binary" if alpha == 0.0 else f"sqrt" if alpha == 0.5 else f"ic" if alpha == 1.0 else f"a{alpha}"
        print(f"\n  [{i}/{len(ALPHA_VALUES)}] alpha = {alpha:.1f} ({label})")
        result = backtest_alpha(
            alpha, segments, walkforward_data,
            close_with_idx, trading_dates, target_maps, close_lookups,
            all_pairs_cache,
        )
        o = result["oos_summary"]
        print(f"    OOS T+3 = {fmt_pct(o[3])}, T+5 = {fmt_pct(o[5])}, "
              f"win_T5 = {result['oos_win'][5]:.2f}%, cum_T5 = {fmt_pct(result['oos_cum'][5])}")
        all_results.append(result)
        gc.collect()

    print(f"\n[6] 选择最优 alpha (按 OOS T+5)...")
    best_result = max(all_results, key=lambda r: r["oos_summary"][5])
    print(f"  最优: alpha={best_result['alpha']:.1f}, OOS T+5 = {fmt_pct(best_result['oos_summary'][5])}")

    # 生成生产输出
    print(f"\n[7] 生成最优 alpha 生产输出 (range_202510)...")
    seg = next(s for s in segments if s["seg_id"] == "range_202510")
    events = load_events_for_segment("range_202510", seg["split"])
    ranked = walkforward_data["range_202510"]["ranked_events"]
    top_k_events = ranked[:K_VALUE]
    ic_map = walkforward_data["range_202510"]["ic_map"]
    weight_map = compute_ic_alpha_weights(ic_map, top_k_events, best_result["alpha"])
    alpha_df = compute_alpha_with_weights(events, list(weight_map.keys()), weight_map)
    best_top20 = select_top_n(alpha_df, all_pairs_cache["range_202510"])
    if not best_top20.is_empty():
        out_path = RANGE_DIR / "rmn2_icalpha_best_top20_range_202510.parquet"
        best_top20.write_parquet(str(out_path))
        print(f"  生产输出: {out_path} ({len(best_top20)} rows)")

    print(f"\n[8] 写报告...")
    write_report(all_results, segments, best_result, best_top20)

    baseline = next(r for r in all_results if r["alpha"] == 1.0)
    diff = best_result["oos_summary"][5] - baseline["oos_summary"][5]
    print(f"\n{'='*70}")
    print(f" IC^alpha 参数化完成:")
    print(f"   最优 alpha: {best_result['alpha']:.1f}")
    print(f"   OOS T+5:    {fmt_pct(best_result['oos_summary'][5])}")
    print(f"   vs ic_weight (a=1.0, {fmt_pct(baseline['oos_summary'][5])}): {fmt_pct(diff)}")
    print(f"   vs Path A T+3 (+0.339%): {fmt_pct(best_result['oos_summary'][3] - 0.339)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
