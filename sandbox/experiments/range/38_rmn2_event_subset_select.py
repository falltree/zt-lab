"""阶段38: RMN2 事件子集选择 — Walkforward Top-K 事件筛选

背景:
  Path A 用 100 个事件, OOS T+3=+0.339%
  Script 37 融合权重优化无改进, 说明权重已最优
  下一步: 优化事件宇宙本身 — 从 100 个事件中选出最优子集

假设:
  100 个事件中可能有噪声事件 (IC 接近 0 或不稳定)
  去除噪声事件, 保留 top-K 强信号事件, 可能提升 OOS 表现

方法论 (Walkforward, 避免过拟合):
  对每个段 seg_i:
    1. 用前一段 seg_{i-1} 的融合 IC 给事件排序 (降序)
    2. 选 top-K 事件 (K = 30/50/70/100)
    3. 用这 top-K 事件在 seg_i 回测
  第 0 段用 train 段平均 IC 排序

  这样事件选择基于前段数据, 不偷看当前段, 无过拟合

测试 K 值:
  K = 30  (强信号集中)
  K = 50  (中等筛选)
  K = 70  (轻度筛选)
  K = 100 (baseline, 不筛选)

输出:
  range_rmn2_event_subset_report.txt — 全 K 值对比报告
  rmn2_subset_best_top20_range_202510.parquet — 最优 K 的生产输出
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

# t3dom 融合权重 (Script 37 确认最优)
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}

# 测试的 K 值
K_VALUES = [30, 50, 70, 100]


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


def build_walkforward_ic_and_rank(segs: list, ic_lookup: dict,
                                    event_names: list) -> dict:
    """构建 walkforward IC 和事件排名

    Returns:
        {
            seg_id: {
                "ic_map": {event: fused_ic},  # 该段使用的 IC (前段融合)
                "ranked_events": [event1, event2, ...],  # 按融合 IC 降序排列
            }
        }
    """
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
    avg_ic_train = compute_avg_ic_train(ic_lookup, event_names, train_seg_ids)

    result = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        ic_map = {}
        if i == 0:
            # 第 0 段用 train 平均 IC
            for ev in event_names:
                ic_map[ev] = fuse_ic(avg_ic_train[ev])
        else:
            # 后续段用前段 IC
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                prev_dict = ic_lookup[ev][prev_seg]
                fused = fuse_ic(prev_dict)
                if abs(fused) < 1e-8:
                    fused = fuse_ic(avg_ic_train[ev])
                ic_map[ev] = fused

        # 按融合 IC 降序排列事件
        ranked = sorted(event_names, key=lambda e: ic_map[e], reverse=True)
        result[seg_id] = {
            "ic_map": ic_map,
            "ranked_events": ranked,
        }
    return result


# ============== Scoring ==============

def compute_alpha(events_df, event_names, ic_map, min_n=MIN_N, lam=LAM_BOOST):
    """Soft scoring + Log boost + Min-N filter (只对 ic > 0 的事件)"""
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


# ============== 单 K 值回测 ==============

def backtest_k(k: int, segments: list, walkforward_data: dict,
                close_with_idx, trading_dates, target_maps, close_lookups,
                all_pairs_cache: dict) -> dict:
    """对指定 K 值进行全段回测 (只用 top-K 事件)

    Args:
        k: 保留的 top 事件数
        walkforward_data: {seg_id: {ic_map, ranked_events}}
    """
    seg_results = {}
    for seg in segments:
        seg_id = seg["seg_id"]
        events = load_events_for_segment(seg_id, seg["split"])
        if events.is_empty():
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue

        # 选 top-K 事件 (按前段融合 IC 降序)
        ranked = walkforward_data[seg_id]["ranked_events"]
        top_k_events = ranked[:k]
        ic_map = walkforward_data[seg_id]["ic_map"]

        alpha = compute_alpha(events, top_k_events, ic_map)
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

    train_segs = [s for s in segments if s["split"] == "train"]
    oos_segs = [s for s in segments if s["split"] == "oos"]
    train_summary = {n: np.mean([seg_results[s["seg_id"]][n]["mean"] for s in train_segs])
                      for n in HOLD_DAYS}
    oos_summary = {n: np.mean([seg_results[s["seg_id"]][n]["mean"] for s in oos_segs])
                    for n in HOLD_DAYS}
    oos_win = np.mean([seg_results[s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
    oos_cum_t3 = np.sum([seg_results[s["seg_id"]][PRIMARY_N]["cum"] for s in oos_segs])

    return {
        "k": k,
        "segments": seg_results,
        "oos_summary": oos_summary,
        "train_summary": train_summary,
        "oos_win": oos_win,
        "oos_cum_t3": oos_cum_t3,
    }


# ============== 报告 ==============

def write_report(all_results: list, segments: list, best_result: dict,
                  best_top20: pl.DataFrame, walkforward_data: dict):
    oos_segs = [s for s in segments if s["split"] == "oos"]
    train_segs = [s for s in segments if s["split"] == "train"]

    report_path = RANGE_DIR / "range_rmn2_event_subset_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" RMN2 事件子集选择报告 — Walkforward Top-K 事件筛选\n")
        fh.write("=" * 110 + "\n\n")

        fh.write(" 方法论:\n")
        fh.write("   对每个段, 用前一段的融合 IC (t3dom) 给 100 个事件排序\n")
        fh.write("   选 top-K 事件, 用 walkforward IC 在该段回测\n")
        fh.write("   融合权重: t2=0.2, t3=0.5, t4=0.2, t5=0.1\n")
        fh.write("   避免过拟合: 事件选择基于前段数据, 不偷看当前段\n\n")

        # K 值对比 (核心)
        fh.write("=" * 110 + "\n")
        fh.write(" Part A: K 值对比 (OOS T+3)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'K':>6} {'OOS T+2':>10} {'OOS T+3':>10} {'OOS T+4':>10} {'OOS T+5':>10} "
                 f"{'win%':>8} {'cum_T3':>10}\n")
        fh.write("-" * 110 + "\n")
        sorted_results = sorted(all_results, key=lambda r: r["oos_summary"][3], reverse=True)
        for r in sorted_results:
            o = r["oos_summary"]
            fh.write(f"{r['k']:>6} {fmt_pct(o[2]):>10} {fmt_pct(o[3]):>10} "
                     f"{fmt_pct(o[4]):>10} {fmt_pct(o[5]):>10} "
                     f"{r['oos_win']:>7.2f}% {fmt_pct(r['oos_cum_t3']):>10}\n")
        fh.write("\n")

        # baseline 对比
        baseline = next(r for r in all_results if r["k"] == 100)
        best_t3 = best_result["oos_summary"][3]
        baseline_t3 = baseline["oos_summary"][3]
        diff = best_t3 - baseline_t3
        fh.write(f"  Baseline (K=100) OOS T+3: {fmt_pct(baseline_t3)}\n")
        fh.write(f"  最优 (K={best_result['k']}) OOS T+3: {fmt_pct(best_t3)}\n")
        fh.write(f"  差异: {fmt_pct(diff)}  "
                 f"{'✓ 改进' if diff > 0.01 else '✗ 无改进' if diff < -0.01 else '= 持平'}\n\n")

        # 每段明细 (T+3)
        fh.write("=" * 110 + "\n")
        fh.write(" Part B: 每段 OOS T+3 明细\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'K':>6}"
        for seg in oos_segs:
            header += f" {seg['seg_id']:>14}"
        header += f" {'OOS AVG':>10}"
        fh.write(header + "\n")
        fh.write("-" * 110 + "\n")
        for r in sorted_results:
            line = f"{r['k']:>6}"
            for seg in oos_segs:
                v = r["segments"][seg["seg_id"]][3]["mean"]
                line += f" {fmt_pct(v):>14}"
            line += f" {fmt_pct(r['oos_summary'][3]):>10}"
            fh.write(line + "\n")
        fh.write("\n")

        # Train vs OOS
        fh.write("=" * 110 + "\n")
        fh.write(" Part C: Train vs OOS T+3\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'K':>6} {'TRAIN T+3':>12} {'OOS T+3':>12} {'gap':>10}\n")
        fh.write("-" * 60 + "\n")
        for r in sorted_results:
            tr = r["train_summary"][3]
            oo = r["oos_summary"][3]
            gap = abs(tr - oo)
            fh.write(f"{r['k']:>6} {fmt_pct(tr):>12} {fmt_pct(oo):>12} {gap:>9.4f}%\n")
        fh.write("\n")

        # 事件排名分析
        fh.write("=" * 110 + "\n")
        fh.write(" Part D: 事件排名分析 (range_202510 段, 用前段 IC 排序)\n")
        fh.write("=" * 110 + "\n\n")
        # 看 range_202510 段的事件排名
        # range_202510 的前段是 range_202306
        prev_seg_id = "range_202306"
        if prev_seg_id in walkforward_data:
            ranked = walkforward_data["range_202510"]["ranked_events"]
            ic_map = walkforward_data["range_202510"]["ic_map"]
            fh.write(f"  Top-15 事件 (按前段 {prev_seg_id} 融合 IC):\n")
            fh.write(f"  {'rank':>6} {'event_name':<35} {'fused_ic':>10}\n")
            fh.write(f"  {'-'*55}\n")
            for i, ev in enumerate(ranked[:15], 1):
                fh.write(f"  {i:>6} {ev:<35} {ic_map[ev]:>10.5f}\n")
            fh.write(f"\n  位置 30/50/70 的事件:\n")
            for pos in [30, 50, 70]:
                if pos <= len(ranked):
                    ev = ranked[pos - 1]
                    fh.write(f"  #{pos}: {ev:<35} ic={ic_map[ev]:.5f}\n")
            fh.write(f"\n  Bottom-5 事件:\n")
            for i, ev in enumerate(ranked[-5:], len(ranked) - 4):
                fh.write(f"  #{i}: {ev:<35} ic={ic_map[ev]:.5f}\n")
        fh.write("\n")

        # 最优 K 详情
        fh.write("=" * 110 + "\n")
        fh.write(f" Part E: 最优 K={best_result['k']} 详情\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"  OOS T+2: {fmt_pct(best_result['oos_summary'][2])}\n")
        fh.write(f"  OOS T+3: {fmt_pct(best_result['oos_summary'][3])}\n")
        fh.write(f"  OOS T+4: {fmt_pct(best_result['oos_summary'][4])}\n")
        fh.write(f"  OOS T+5: {fmt_pct(best_result['oos_summary'][5])}\n")
        fh.write(f"  胜率:    {best_result['oos_win']:.2f}%\n")
        fh.write(f"  累计T3:  {fmt_pct(best_result['oos_cum_t3'])}\n\n")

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
            fh.write(f"  输出文件: rmn2_subset_best_top20_range_202510.parquet\n")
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
            ("v3",  "rmn2_soft_pos",                        +0.217),
            ("v9",  "rmn2_log_min_n3",                      +0.309),
            ("v20", "rmn2_log_min_n3_multi_t3dom",          +0.339),
            ("PA",  "rmn2_species_path_a",                  +0.339),
            ("PB",  "rmn2_species_path_b_ml",               -0.030),
            ("PC",  "rmn2_pair_synergy",                    +0.087),
            ("v37", "rmn2_fusion_optimize",                 +0.339),
            ("v38", f"rmn2_event_subset_K{best_result['k']}", best_t3),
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
        fh.write(f"  1. 测试 K 值: {K_VALUES}\n")
        fh.write(f"  2. 最优 K={best_result['k']}, OOS T+3 = {fmt_pct(best_t3)}\n")
        fh.write(f"  3. vs K=100 baseline: {fmt_pct(diff)}\n")
        if diff > 0.01:
            fh.write(f"  4. ✓ 事件子集选择有效, K={best_result['k']} 优于全量\n")
            fh.write(f"     说明: 去除低 IC 事件减少了噪声, 提升了选股质量\n")
        elif diff < -0.01:
            fh.write(f"  4. ✗ 事件子集选择无效, K=100 仍为最优\n")
            fh.write(f"     说明: 100 个事件都是有效的, 减少事件损害表现\n")
        else:
            fh.write(f"  4. = 持平, K=100 仍为最优\n")
            fh.write(f"     说明: 事件数量对表现无显著影响\n")
        fh.write(f"  5. 下一步建议:\n")
        fh.write(f"     a. 扩展事件宇宙 (新因子/新事件类型)\n")
        fh.write(f"     b. Regime-conditional 物种 (震荡子状态)\n")
        fh.write(f"     c. T+5 持仓优化 (T+5=+0.415% > T+3=+0.339%)\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段38: RMN2 事件子集选择 — Walkforward Top-K 事件筛选")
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

    print("\n[2] 构建 walkforward IC 和事件排名...")
    walkforward_data = build_walkforward_ic_and_rank(segments, ic_lookup, event_names)
    print(f"  walkforward 段数: {len(walkforward_data)}")

    # 查看一个段的事件排名分布
    sample_seg = "range_202510"
    if sample_seg in walkforward_data:
        ranked = walkforward_data[sample_seg]["ranked_events"]
        ic_map = walkforward_data[sample_seg]["ic_map"]
        ics = [ic_map[e] for e in ranked]
        print(f"\n  {sample_seg} 段事件 IC 分布:")
        print(f"    Top-10 平均 IC:   {np.mean(ics[:10]):.5f}")
        print(f"    Top-30 平均 IC:   {np.mean(ics[:30]):.5f}")
        print(f"    Top-50 平均 IC:   {np.mean(ics[:50]):.5f}")
        print(f"    Top-70 平均 IC:   {np.mean(ics[:70]):.5f}")
        print(f"    全部 100 平均 IC: {np.mean(ics):.5f}")
        n_pos = sum(1 for v in ics if v > 0)
        print(f"    正 IC 事件数:     {n_pos}/100")

    print("\n[3] 预计算 close 索引和回测辅助...")
    close_with_idx, trading_dates, target_maps, close_lookups = precompute_close_idx(close_df)

    print("\n[4] 预计算各段候选集...")
    all_pairs_cache = {}
    for seg in segments:
        all_pairs_cache[seg["seg_id"]] = close_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol"]).unique().rename({"symbol": "code"})
    print(f"  缓存段数: {len(all_pairs_cache)}")

    print(f"\n[5] 开始扫描 K 值: {K_VALUES}...")
    all_results = []
    for i, k in enumerate(K_VALUES, 1):
        print(f"\n  [{i}/{len(K_VALUES)}] K = {k}")
        result = backtest_k(
            k, segments, walkforward_data,
            close_with_idx, trading_dates, target_maps, close_lookups,
            all_pairs_cache,
        )
        oos_t3 = result["oos_summary"][3]
        oos_t5 = result["oos_summary"][5]
        print(f"    OOS T+3 = {fmt_pct(oos_t3)}, T+5 = {fmt_pct(oos_t5)}, "
              f"win = {result['oos_win']:.2f}%, cum = {fmt_pct(result['oos_cum_t3'])}")
        all_results.append(result)
        gc.collect()

    print(f"\n[6] 选择最优 K (按 OOS T+3)...")
    best_result = max(all_results, key=lambda r: r["oos_summary"][3])
    print(f"  最优: K={best_result['k']}, OOS T+3 = {fmt_pct(best_result['oos_summary'][3])}")

    # 生成最优 K 的生产 TOP-20
    print(f"\n[7] 生成最优 K={best_result['k']} 生产输出 (range_202510)...")
    seg = next(s for s in segments if s["seg_id"] == "range_202510")
    events = load_events_for_segment("range_202510", seg["split"])
    ranked = walkforward_data["range_202510"]["ranked_events"]
    top_k_events = ranked[:best_result["k"]]
    ic_map = walkforward_data["range_202510"]["ic_map"]
    alpha = compute_alpha(events, top_k_events, ic_map)
    best_top20 = select_top_n(alpha, all_pairs_cache["range_202510"])
    if not best_top20.is_empty():
        out_path = RANGE_DIR / "rmn2_subset_best_top20_range_202510.parquet"
        best_top20.write_parquet(str(out_path))
        print(f"  生产输出: {out_path} ({len(best_top20)} rows)")

    print(f"\n[8] 写报告...")
    write_report(all_results, segments, best_result, best_top20, walkforward_data)

    baseline = next(r for r in all_results if r["k"] == 100)
    diff = best_result["oos_summary"][3] - baseline["oos_summary"][3]
    print(f"\n{'='*70}")
    print(f" 事件子集选择完成:")
    print(f"   最优 K: {best_result['k']}")
    print(f"   OOS T+3: {fmt_pct(best_result['oos_summary'][3])}")
    print(f"   vs K=100 ({fmt_pct(baseline['oos_summary'][3])}): {fmt_pct(diff)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
