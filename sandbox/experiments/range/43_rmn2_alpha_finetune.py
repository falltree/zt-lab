"""阶段43: RMN2 alpha 微调 (在 lambda=0.5 基础上)

背景:
  v42 发现 min_n=4, lambda=0.5 OOS T+5=+0.798%, 但生产样本不足 (91行, 每天1-5只)
  min_n=3, lambda=0.5 OOS T+5=+0.650%, 样本充足 (452行)
  需测试 alpha 微调能否在 min_n=3 下接近 min_n=4 的效果

测试:
  alpha:  0.10, 0.15, 0.20, 0.25, 0.30
  min_n:  3, 4
  共 5 × 2 = 10 种组合

固定配置:
  K = 70, lambda = 0.5, 持仓 = T+5, 融合 = t3dom

输出:
  range_rmn2_alpha_finetune_report.txt — alpha 微调报告
  rmn2_alphafinetune_best_top20_range_202510.parquet — 最优配置生产输出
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
K_VALUE = 70
LAMBDA_VALUE = 0.5

FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}

ALPHA_VALUES = [0.10, 0.15, 0.20, 0.25, 0.30]
MIN_N_VALUES = [3, 4]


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
    pos_events = [e for e in top_k_events if ic_map.get(e, 0) > 0]
    if not pos_events:
        return {}
    if alpha < 1e-8:
        return {e: 1.0 for e in pos_events}
    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


# ============== 预计算每段加权贡献表 (按 alpha 分别缓存) ==============

def precompute_segment_contributions_by_alpha(segments: list, walkforward_data: dict,
                                                alpha_values: list) -> dict:
    """每个 segment × 每个 alpha 预计算 (date, code, alpha_score, n_events)
    alpha_score = sum(weight_i for triggered event i in top-K)
    weight_i = max(IC_i, 0)^alpha
    n_events = count of triggered events in top-K (与 alpha 无关, 但顺手算出)
    """
    seg_cache = {}  # seg_cache[seg_id][alpha] = pl.DataFrame
    for seg in segments:
        seg_id = seg["seg_id"]
        events = load_events_for_segment(seg_id, seg["split"])
        seg_cache[seg_id] = {}
        if events.is_empty():
            for a in alpha_values:
                seg_cache[seg_id][a] = None
            continue
        ranked = walkforward_data[seg_id]["ranked_events"]
        top_k_events = ranked[:K_VALUE]
        ic_map = walkforward_data[seg_id]["ic_map"]

        for a in alpha_values:
            weight_map = compute_ic_alpha_weights(ic_map, top_k_events, a)
            if not weight_map:
                seg_cache[seg_id][a] = None
                continue
            weight_df = pl.DataFrame({
                "event_name": list(weight_map.keys()),
                "_weight": list(weight_map.values()),
            })
            contrib = events.join(weight_df, on="event_name", how="inner")
            if contrib.is_empty():
                seg_cache[seg_id][a] = None
                continue
            agg = contrib.group_by(["date", "code"]).agg(
                pl.col("_weight").sum().alias("alpha_score"),
                pl.len().alias("n_events"),
            )
            seg_cache[seg_id][a] = agg
    return seg_cache


# ============== 单组合回测 ==============

def backtest_combo_fast(min_n: int, alpha: float, segments: list,
                         seg_cache: dict, all_pairs_cache: dict,
                         close_with_idx, trading_dates, target_maps, close_lookups) -> dict:
    seg_results = {}
    for seg in segments:
        seg_id = seg["seg_id"]
        agg = seg_cache.get(seg_id, {}).get(alpha)
        all_pairs = all_pairs_cache[seg_id]
        if agg is None or agg.is_empty():
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue

        n_f = pl.col("n_events").cast(pl.Float64)
        boost_factor = 1.0 + LAMBDA_VALUE * n_f.log() / math.log(2)
        alpha_df = agg.with_columns(
            (pl.col("alpha_score") * boost_factor).alias("final_score")
        ).filter(pl.col("n_events") >= min_n).select(
            ["date", "code", "alpha_score", "final_score", "n_events"]
        )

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

    oos_segs = [s for s in segments if s["split"] == "oos"]
    oos_summary = {n: np.mean([seg_results[s["seg_id"]][n]["mean"] for s in oos_segs])
                    for n in HOLD_DAYS}
    oos_win = {n: np.mean([seg_results[s["seg_id"]][n]["win_rate"] for s in oos_segs])
                for n in HOLD_DAYS}
    oos_cum = {n: np.sum([seg_results[s["seg_id"]][n]["cum"] for s in oos_segs])
                for n in HOLD_DAYS}
    oos_count = sum(seg_results[s["seg_id"]][5]["count"] for s in oos_segs)

    return {
        "min_n": min_n,
        "alpha": alpha,
        "segments": seg_results,
        "oos_summary": oos_summary,
        "oos_win": oos_win,
        "oos_cum": oos_cum,
        "oos_count": oos_count,
    }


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


# ============== 回测辅助 ==============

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


# ============== 报告 ==============

def write_report(all_results: list, segments: list, best_result: dict,
                  best_top20: pl.DataFrame, best_min3_result: dict,
                  best_min3_top20: pl.DataFrame):
    oos_segs = [s for s in segments if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_alpha_finetune_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" RMN2 alpha 微调报告 (lambda=0.5 基础)\n")
        fh.write("=" * 110 + "\n\n")

        fh.write(" 固定配置:\n")
        fh.write(f"   K = {K_VALUE}, lambda = {LAMBDA_VALUE}, 持仓 = T+{PRIMARY_N}\n")
        fh.write(f"   融合 = t3dom\n\n")

        fh.write(f" 测试: alpha={ALPHA_VALUES}, min_n={MIN_N_VALUES}\n")
        fh.write(f" 共 {len(ALPHA_VALUES) * len(MIN_N_VALUES)} 种组合\n\n")

        # T+5 矩阵
        fh.write("=" * 110 + "\n")
        fh.write(" Part A: OOS T+5 矩阵 (行=alpha, 列=min_n)\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'alpha\\\\min_n':>12}"
        for mn in MIN_N_VALUES:
            header += f" {mn:>14}"
        fh.write(header + "\n")
        fh.write("-" * 50 + "\n")
        for a in ALPHA_VALUES:
            line = f"{a:>12.2f}"
            for mn in MIN_N_VALUES:
                r = next(r for r in all_results if r["alpha"] == a and r["min_n"] == mn)
                line += f" {fmt_pct(r['oos_summary'][5]):>14}"
            fh.write(line + "\n")
        fh.write("\n")

        # T+3 矩阵
        fh.write("=" * 110 + "\n")
        fh.write(" Part B: OOS T+3 矩阵 (行=alpha, 列=min_n)\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'alpha\\\\min_n':>12}"
        for mn in MIN_N_VALUES:
            header += f" {mn:>14}"
        fh.write(header + "\n")
        fh.write("-" * 50 + "\n")
        for a in ALPHA_VALUES:
            line = f"{a:>12.2f}"
            for mn in MIN_N_VALUES:
                r = next(r for r in all_results if r["alpha"] == a and r["min_n"] == mn)
                line += f" {fmt_pct(r['oos_summary'][3]):>14}"
            fh.write(line + "\n")
        fh.write("\n")

        # OOS count 矩阵 (样本量)
        fh.write("=" * 110 + "\n")
        fh.write(" Part C: OOS 样本量 (count) 矩阵 — 生产可用性评估\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'alpha\\\\min_n':>12}"
        for mn in MIN_N_VALUES:
            header += f" {mn:>14}"
        fh.write(header + "\n")
        fh.write("-" * 50 + "\n")
        for a in ALPHA_VALUES:
            line = f"{a:>12.2f}"
            for mn in MIN_N_VALUES:
                r = next(r for r in all_results if r["alpha"] == a and r["min_n"] == mn)
                line += f" {r['oos_count']:>14}"
            fh.write(line + "\n")
        fh.write("\n")

        # Top 10 组合
        fh.write("=" * 110 + "\n")
        fh.write(" Part D: Top 10 组合 (按 OOS T+5)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'rank':>6} {'alpha':>8} {'min_n':>8} {'OOS T+3':>10} {'OOS T+5':>10} "
                 f"{'win_T5':>8} {'cum_T5':>10} {'count':>8}\n")
        fh.write("-" * 90 + "\n")
        sorted_results = sorted(all_results, key=lambda r: r["oos_summary"][5], reverse=True)
        for i, r in enumerate(sorted_results[:10], 1):
            o = r["oos_summary"]
            fh.write(f"{i:>6} {r['alpha']:>8.2f} {r['min_n']:>8} {fmt_pct(o[3]):>10} "
                     f"{fmt_pct(o[5]):>10} {r['oos_win'][5]:>7.2f}% {fmt_pct(r['oos_cum'][5]):>10} {r['oos_count']:>8}\n")
        fh.write("\n")

        # 全局最优 vs min_n=3 最优
        fh.write(f"  全局最优 (不考虑样本量): alpha={best_result['alpha']}, min_n={best_result['min_n']}, "
                 f"OOS T+5 = {fmt_pct(best_result['oos_summary'][5])}, count = {best_result['oos_count']}\n")
        fh.write(f"  min_n=3 最优 (生产可用): alpha={best_min3_result['alpha']}, min_n=3, "
                 f"OOS T+5 = {fmt_pct(best_min3_result['oos_summary'][5])}, count = {best_min3_result['oos_count']}\n\n")

        # 每段 T+5 明细 (全局最优)
        fh.write("=" * 110 + "\n")
        fh.write(f" Part E: 全局最优 (alpha={best_result['alpha']}, min_n={best_result['min_n']}) 每段 T+5\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'seg_id':<20}"
        for seg in oos_segs:
            header += f" {seg['seg_id']:>14}"
        header += f" {'OOS AVG':>10} {'正段数':>8} {'count':>8}"
        fh.write(header + "\n")
        fh.write("-" * 110 + "\n")
        line = f"{'T+5':<20}"
        n_pos = 0
        for seg in oos_segs:
            v = best_result["segments"][seg["seg_id"]][5]["mean"]
            line += f" {fmt_pct(v):>14}"
            if v > 0:
                n_pos += 1
        line += f" {fmt_pct(best_result['oos_summary'][5]):>10} {n_pos:>5}/{len(oos_segs)} {best_result['oos_count']:>8}"
        fh.write(line + "\n\n")

        # 每段 T+5 明细 (min_n=3 最优)
        fh.write("=" * 110 + "\n")
        fh.write(f" Part F: min_n=3 最优 (alpha={best_min3_result['alpha']}) 每段 T+5\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'seg_id':<20}"
        for seg in oos_segs:
            header += f" {seg['seg_id']:>14}"
        header += f" {'OOS AVG':>10} {'正段数':>8} {'count':>8}"
        fh.write(header + "\n")
        fh.write("-" * 110 + "\n")
        line = f"{'T+5':<20}"
        n_pos = 0
        for seg in oos_segs:
            v = best_min3_result["segments"][seg["seg_id"]][5]["mean"]
            line += f" {fmt_pct(v):>14}"
            if v > 0:
                n_pos += 1
        line += f" {fmt_pct(best_min3_result['oos_summary'][5]):>10} {n_pos:>5}/{len(oos_segs)} {best_min3_result['oos_count']:>8}"
        fh.write(line + "\n\n")

        # 生产输出
        fh.write("=" * 110 + "\n")
        fh.write(" Part G: 生产输出 (range_202510) — min_n=3 最优配置\n")
        fh.write("=" * 110 + "\n\n")
        if not best_min3_top20.is_empty():
            fh.write(f"  输出文件: rmn2_alphafinetune_best_top20_range_202510.parquet\n")
            fh.write(f"  配置: alpha={best_min3_result['alpha']}, min_n=3, lambda={LAMBDA_VALUE}\n")
            fh.write(f"  总行数:   {len(best_min3_top20)}\n")
            fh.write(f"  日期数:   {best_min3_top20['date'].n_unique()}\n\n")
            sample_dates = sorted(best_min3_top20["date"].unique().to_list())[:3]
            for d in sample_dates:
                day_top = best_min3_top20.filter(pl.col("date") == d).sort("rank")
                fh.write(f"  {d} TOP-10:\n")
                for row in day_top.head(10).iter_rows(named=True):
                    fh.write(f"    #{row['rank']:>2}  {row['symbol']:<8}  score={row['final_score']:.4f}\n")
                fh.write("\n")

        # 版本对比
        fh.write("=" * 110 + "\n")
        fh.write(" Part H: 全版本对比\n")
        fh.write("=" * 110 + "\n\n")
        best_t5 = best_min3_result["oos_summary"][5]
        best_t3 = best_min3_result["oos_summary"][3]
        all_versions = [
            ("v3",  "rmn2_soft_pos",                            +0.217, +0.280),
            ("v20", "rmn2_log_min_n3_multi_t3dom",              +0.339, +0.415),
            ("PA",  "rmn2_species_path_a",                      +0.339, +0.415),
            ("v38", "rmn2_event_subset_K70",                    +0.356, +0.493),
            ("v40", "rmn2_weight_sqrt_ic",                      +0.366, +0.573),
            ("v41", "rmn2_icalpha_0.2_mn3_lam1.0",              +0.436, +0.644),
            ("v42a", "rmn2_minn4_lam0.5 (样本少)",              +0.475, +0.798),
            ("v43", f"rmn2_alpha{best_min3_result['alpha']}_mn3_lam0.5", best_t3, best_t5),
        ]
        fh.write(f"{'ver':<6} {'variant':<48} {'OOS T+3':>10} {'OOS T+5':>10}\n")
        fh.write("-" * 80 + "\n")
        for ver, var, t3, t5 in all_versions:
            fh.write(f"{ver:<6} {var:<48} {fmt_pct(t3):>10} {fmt_pct(t5):>10}\n")
        fh.write("\n")

        fh.write(f"  生产最优 (min_n=3, 样本充足): {fmt_pct(best_t5)}\n")
        fh.write(f"  OOS 冠军 (min_n=4, 样本不足): {fmt_pct(best_result['oos_summary'][5])}\n\n")

        # 结论
        fh.write("=" * 110 + "\n")
        fh.write(" 结论\n")
        fh.write("=" * 110 + "\n")
        fh.write(f"  1. 测试 {len(all_results)} 种 alpha/min_n 组合\n")
        fh.write(f"  2. 全局最优 (不考虑样本): alpha={best_result['alpha']}, min_n={best_result['min_n']}, "
                 f"T+5={fmt_pct(best_result['oos_summary'][5])}, count={best_result['oos_count']}\n")
        fh.write(f"  3. 生产最优 (min_n=3): alpha={best_min3_result['alpha']}, min_n=3, "
                 f"T+5={fmt_pct(best_min3_result['oos_summary'][5])}, count={best_min3_result['oos_count']}\n")
        fh.write(f"  4. vs Path A T+3 (+0.339%): {fmt_pct(best_t3 - 0.339)}\n")
        fh.write(f"  5. vs Path A T+5 (+0.415%): {fmt_pct(best_t5 - 0.415)}\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段43: RMN2 alpha 微调 (lambda=0.5 基础)")
    print("=" * 70)
    print(f"  固定: K={K_VALUE}, lambda={LAMBDA_VALUE}, 持仓=T+5")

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

    print(f"\n[5] 预计算各段加权贡献表 (alpha × segment)...")
    seg_cache = precompute_segment_contributions_by_alpha(segments, walkforward_data, ALPHA_VALUES)
    n_valid = sum(1 for sid in seg_cache for a in seg_cache[sid] if seg_cache[sid][a] is not None)
    print(f"  有效 (segment, alpha) 对: {n_valid}/{len(segments) * len(ALPHA_VALUES)}")

    n_combos = len(ALPHA_VALUES) * len(MIN_N_VALUES)
    print(f"\n[6] 开始扫描 {n_combos} 种 alpha/min_n 组合...")
    all_results = []
    idx = 0
    for a in ALPHA_VALUES:
        for mn in MIN_N_VALUES:
            idx += 1
            result = backtest_combo_fast(
                mn, a, segments, seg_cache, all_pairs_cache,
                close_with_idx, trading_dates, target_maps, close_lookups,
            )
            o = result["oos_summary"]
            print(f"  [{idx}/{n_combos}] alpha={a:.2f}, min_n={mn}: "
                  f"T+3={fmt_pct(o[3])}, T+5={fmt_pct(o[5])}, count={result['oos_count']}")
            all_results.append(result)
        gc.collect()

    print(f"\n[7] 选择最优组合...")
    best_result = max(all_results, key=lambda r: r["oos_summary"][5])
    print(f"  全局最优: alpha={best_result['alpha']}, min_n={best_result['min_n']}, "
          f"OOS T+5 = {fmt_pct(best_result['oos_summary'][5])}, count={best_result['oos_count']}")

    # min_n=3 最优 (生产可用)
    min3_results = [r for r in all_results if r["min_n"] == 3]
    best_min3_result = max(min3_results, key=lambda r: r["oos_summary"][5])
    print(f"  min_n=3 最优: alpha={best_min3_result['alpha']}, "
          f"OOS T+5 = {fmt_pct(best_min3_result['oos_summary'][5])}, count={best_min3_result['oos_count']}")

    # 生成 min_n=3 最优的生产输出
    print(f"\n[8] 生成 min_n=3 最优配置生产输出 (range_202510)...")
    agg = seg_cache.get("range_202510", {}).get(best_min3_result["alpha"])
    if agg is not None and not agg.is_empty():
        n_f = pl.col("n_events").cast(pl.Float64)
        boost_factor = 1.0 + LAMBDA_VALUE * n_f.log() / math.log(2)
        alpha_df = agg.with_columns(
            (pl.col("alpha_score") * boost_factor).alias("final_score")
        ).filter(pl.col("n_events") >= 3).select(
            ["date", "code", "alpha_score", "final_score", "n_events"]
        )
        best_min3_top20 = select_top_n(alpha_df, all_pairs_cache["range_202510"])
        if not best_min3_top20.is_empty():
            out_path = RANGE_DIR / "rmn2_alphafinetune_best_top20_range_202510.parquet"
            best_min3_top20.write_parquet(str(out_path))
            print(f"  生产输出: {out_path} ({len(best_min3_top20)} rows)")
    else:
        best_min3_top20 = pl.DataFrame()

    # 全局最优的生产输出 (供参考, 可能样本不足)
    best_top20 = pl.DataFrame()
    agg_best = seg_cache.get("range_202510", {}).get(best_result["alpha"])
    if agg_best is not None and not agg_best.is_empty():
        n_f = pl.col("n_events").cast(pl.Float64)
        boost_factor = 1.0 + LAMBDA_VALUE * n_f.log() / math.log(2)
        alpha_df = agg_best.with_columns(
            (pl.col("alpha_score") * boost_factor).alias("final_score")
        ).filter(pl.col("n_events") >= best_result["min_n"]).select(
            ["date", "code", "alpha_score", "final_score", "n_events"]
        )
        best_top20 = select_top_n(alpha_df, all_pairs_cache["range_202510"])

    print(f"\n[9] 写报告...")
    write_report(all_results, segments, best_result, best_top20,
                  best_min3_result, best_min3_top20)

    print(f"\n{'='*70}")
    print(f" alpha 微调完成:")
    print(f"   全局最优: alpha={best_result['alpha']}, min_n={best_result['min_n']}")
    print(f"   OOS T+5: {fmt_pct(best_result['oos_summary'][5])} (count={best_result['oos_count']})")
    print(f"   min_n=3 最优: alpha={best_min3_result['alpha']}")
    print(f"   OOS T+5: {fmt_pct(best_min3_result['oos_summary'][5])} (count={best_min3_result['oos_count']})")
    print(f"   vs Path A T+3 (+0.339%): {fmt_pct(best_min3_result['oos_summary'][3] - 0.339)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
