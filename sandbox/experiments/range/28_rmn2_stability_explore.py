"""阶段28: RMN v2 IC稳定性加权 — 软过滤替代硬过滤

Script 27 失败总结:
  - 2段等权IC = -0.206% (稀释信号)
  - 正负IC方向 = +0.084% (负IC是噪声)
  - 1段IC + 正IC only 是最优配置

Script 21 失败总结:
  - 硬过滤 high_ic (IC>0.005) = -0.313% (灾难)
  - 原因: 过度过滤, 弱事件提供必要 diversification

新方向: IC稳定性软加权
  当前: wf_ic[seg] = ic[seg-1]  (只看前1段IC值)
  问题: 单段IC可能不稳定, 但硬过滤又太激进
  修复: wf_ic[seg] = ic[seg-1] × stability
    stability = 最近N段中正IC的比例 (0~1)
  优势:
    - 3段都正IC: stability=1.0, IC不变
    - 2/3段正IC: stability=0.67, IC打6.7折
    - 1/3段正IC: stability=0.33, IC打3.3折
    - 0/3段正IC: stability=0.0, IC归零 (等效过滤)
  这比硬过滤更温和, 保留diversification但降低不稳定事件权重

5 变体:
  rmn2_log_min_n3_stab3:     IC × 最近3段正IC比例 (软加权)
  rmn2_log_min_n3_stab2:     IC × 最近2段正IC比例
  rmn2_log_min_n3_hard_stab3: 硬过滤 (最近3段都正IC才用)
  rmn2_log_min_n3_l11:       λ=1.1 baseline (当前最优)
  rmn2_random_fixed:         确定性随机基线

输入:
  range_rmn2_single_ic_matrix.parquet
  range_rmn2_events_{train,oos}.parquet
  range_close_matrix.parquet

输出:
  range_rmn2_stability_explore_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import hashlib
import math
import random
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N_DEFAULT = 20

VARIANTS = ["rmn2_log_min_n3_stab3", "rmn2_log_min_n3_stab2",
            "rmn2_log_min_n3_hard_stab3", "rmn2_log_min_n3_l11",
            "rmn2_random_fixed"]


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


def load_ic_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_single_ic_matrix.parquet"))


def load_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


# ============== Walkforward IC + 稳定性 ==============

def build_walkforward_ic_base(segs: list, ic_matrix: pl.DataFrame,
                               event_names: list) -> tuple:
    """构建基础 walkforward IC 和 IC lookup

    返回:
      walkforward_ic: {seg_id: {event: ic}}  (1段walkforward)
      ic_lookup: {event: {seg_id: ic, "avg_ic_train": float}}
      seg_order: [seg_id, ...]
    """
    seg_order = [s["seg_id"] for s in segs]
    ic_lookup = {}
    for row in ic_matrix.iter_rows(named=True):
        ev = row["event_name"]
        ic_lookup[ev] = {sid: row[sid] for sid in seg_order}
        ic_lookup[ev]["avg_ic_train"] = row["avg_ic_train"]

    walkforward_ic = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        wf = {}
        if i == 0:
            for ev in event_names:
                wf[ev] = ic_lookup[ev]["avg_ic_train"]
        else:
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                prev_ic = ic_lookup[ev][prev_seg]
                wf[ev] = prev_ic if abs(prev_ic) > 1e-8 else ic_lookup[ev]["avg_ic_train"]
        walkforward_ic[seg_id] = wf
    return walkforward_ic, ic_lookup, seg_order


def compute_stability(ic_lookup: dict, ev: str, seg_order: list,
                       i: int, n_lookback: int) -> float:
    """计算事件 ev 在 seg i 前 n_lookback 段的IC稳定性 (正IC比例)

    返回 0.0~1.0
    """
    if i == 0:
        return 1.0
    count_pos = 0
    count_total = 0
    for j in range(max(0, i - n_lookback), i):
        ic = ic_lookup[ev][seg_order[j]]
        if abs(ic) > 1e-8:
            count_total += 1
            if ic > 0:
                count_pos += 1
    if count_total == 0:
        return 1.0
    return count_pos / count_total


def build_walkforward_ic_stab(segs: list, ic_matrix: pl.DataFrame,
                               event_names: list, n_lookback: int,
                               hard_filter: bool = False) -> dict:
    """构建稳定性加权 walkforward IC

    soft: wf_ic = base_ic × stability
    hard: 只保留 stability >= 1.0 的事件 (最近 n_lookback 段都正IC)
    """
    base_wf, ic_lookup, seg_order = build_walkforward_ic_base(segs, ic_matrix, event_names)

    walkforward_ic = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        wf = {}
        for ev in event_names:
            base_ic = base_wf[seg_id][ev]
            stab = compute_stability(ic_lookup, ev, seg_order, i, n_lookback)
            if hard_filter:
                if stab >= 1.0 and base_ic > 0:
                    wf[ev] = base_ic
                else:
                    wf[ev] = 0.0
            else:
                wf[ev] = base_ic * stab
        walkforward_ic[seg_id] = wf
    return walkforward_ic


# ============== Scoring ==============

def compute_alpha_log_min_n(events_df, event_names, ic_map, min_n=3, lam=1.0):
    """log boost + min_n 过滤"""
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


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame,
                  top_n: int = 20) -> pl.DataFrame:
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


def deterministic_seed(d) -> int:
    s = str(d)
    h = hashlib.md5(s.encode()).hexdigest()
    return int(h[:8], 16)


def select_random_fixed(all_pairs: pl.DataFrame, top_n: int) -> pl.DataFrame:
    if all_pairs.is_empty():
        return pl.DataFrame()
    parts = []
    for d in all_pairs["date"].unique().sort().to_list():
        seed = deterministic_seed(d)
        rng = random.Random(seed)
        day_df = all_pairs.filter(pl.col("date") == d)
        codes = day_df["code"].to_list()
        if not codes:
            continue
        n_select = min(top_n, len(codes))
        selected = rng.sample(codes, n_select)
        for rank, sym in enumerate(selected, 1):
            parts.append({"date": d, "symbol": sym, "rank": rank, "final_score": 0.0})
    if not parts:
        return pl.DataFrame()
    return pl.DataFrame(parts)


# ============== 生成 Top20 ==============

def generate_top20(segs: list, ic_matrix: pl.DataFrame, close_df: pl.DataFrame):
    print(f"\n生成 stability explore top20: {VARIANTS}")
    all_events = ic_matrix.select("event_name").to_series().to_list()

    # 构建 4 种 IC map
    wf_base, _, _ = build_walkforward_ic_base(segs, ic_matrix, all_events)
    wf_stab3 = build_walkforward_ic_stab(segs, ic_matrix, all_events, n_lookback=3, hard_filter=False)
    wf_stab2 = build_walkforward_ic_stab(segs, ic_matrix, all_events, n_lookback=2, hard_filter=False)
    wf_hard3 = build_walkforward_ic_stab(segs, ic_matrix, all_events, n_lookback=3, hard_filter=True)

    # 统计每段正IC事件数
    for seg in segs:
        seg_id = seg["seg_id"]
        n_pos_base = sum(1 for e in all_events if wf_base[seg_id].get(e, 0) > 0)
        n_pos_stab3 = sum(1 for e in all_events if wf_stab3[seg_id].get(e, 0) > 0)
        n_pos_hard3 = sum(1 for e in all_events if wf_hard3[seg_id].get(e, 0) > 0)
        print(f"  {seg_id}: base={n_pos_base} pos_events, stab3={n_pos_stab3}, hard3={n_pos_hard3}")

    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]
        print(f"\n  === {seg_id} ({split}) ===")

        events = load_events_for_segment(seg_id, split)
        if events.is_empty():
            print(f"    无事件, 跳过")
            continue
        print(f"    事件: {len(events):,}")

        all_pairs = close_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol"]).unique().rename({"symbol": "code"})

        # 1. stab3: 软加权 3段
        alpha = compute_alpha_log_min_n(events, all_events, wf_stab3[seg_id], min_n=3, lam=1.0)
        top20 = select_top_n(alpha, all_pairs, TOP_N_DEFAULT)
        if not top20.is_empty():
            top20.write_parquet(str(RANGE_DIR / f"rmn2_log_min_n3_stab3_top20_{seg_id}.parquet"))
        ne_str = f"n_ev mean={alpha['n_events'].mean():.1f}" if not alpha.is_empty() else "n_ev=N/A"
        print(f"    rmn2_log_min_n3_stab3: {len(top20)} rows  ({ne_str})")

        # 2. stab2: 软加权 2段
        alpha = compute_alpha_log_min_n(events, all_events, wf_stab2[seg_id], min_n=3, lam=1.0)
        top20 = select_top_n(alpha, all_pairs, TOP_N_DEFAULT)
        if not top20.is_empty():
            top20.write_parquet(str(RANGE_DIR / f"rmn2_log_min_n3_stab2_top20_{seg_id}.parquet"))
        ne_str = f"n_ev mean={alpha['n_events'].mean():.1f}" if not alpha.is_empty() else "n_ev=N/A"
        print(f"    rmn2_log_min_n3_stab2: {len(top20)} rows  ({ne_str})")

        # 3. hard_stab3: 硬过滤 3段都正IC
        alpha = compute_alpha_log_min_n(events, all_events, wf_hard3[seg_id], min_n=3, lam=1.0)
        top20 = select_top_n(alpha, all_pairs, TOP_N_DEFAULT)
        if not top20.is_empty():
            top20.write_parquet(str(RANGE_DIR / f"rmn2_log_min_n3_hard_stab3_top20_{seg_id}.parquet"))
        ne_str = f"n_ev mean={alpha['n_events'].mean():.1f}" if not alpha.is_empty() else "n_ev=N/A"
        print(f"    rmn2_log_min_n3_hard_stab3: {len(top20)} rows  ({ne_str})")

        # 4. l11: λ=1.1 baseline (1段IC, 无稳定性加权)
        alpha = compute_alpha_log_min_n(events, all_events, wf_base[seg_id], min_n=3, lam=1.1)
        top20 = select_top_n(alpha, all_pairs, TOP_N_DEFAULT)
        if not top20.is_empty():
            top20.write_parquet(str(RANGE_DIR / f"rmn2_log_min_n3_l11_top20_{seg_id}.parquet"))
        ne_str = f"n_ev mean={alpha['n_events'].mean():.1f}" if not alpha.is_empty() else "n_ev=N/A"
        print(f"    rmn2_log_min_n3_l11: {len(top20)} rows  ({ne_str})")

        # 5. random_fixed
        rand_top20 = select_random_fixed(all_pairs, TOP_N_DEFAULT)
        if not rand_top20.is_empty():
            rand_top20.write_parquet(str(RANGE_DIR / f"rmn2_random_fixed_top20_{seg_id}.parquet"))
        print(f"    random_fixed: {len(rand_top20)} rows")

        del events, all_pairs
        gc.collect()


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


def compute_profits_fast(top20_df: pl.DataFrame, close_with_idx: pl.DataFrame,
                          trading_dates: list, target_maps: dict,
                          close_lookups: dict) -> pl.DataFrame:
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


def load_top20(variant: str, seg_id: str) -> pl.DataFrame:
    path = RANGE_DIR / f"{variant}_top20_{seg_id}.parquet"
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    if df.is_empty() or "date" not in df.columns:
        return pl.DataFrame()
    return df.select(["date", "symbol", "rank"])


# ============== 报告 ==============

def write_report(results: dict, segs: list):
    train_segs = [s for s in segs if s["split"] == "train"]
    oos_segs = [s for s in segs if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_stability_explore_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN v2 Stability Explore 报告 — IC稳定性软加权\n")
        fh.write(f" 5 变体: {', '.join(VARIANTS)}\n")
        fh.write(" 基线: log_min_n3_l11 (1段IC, λ=1.1) = +0.305%\n")
        fh.write(" 软加权: wf_ic = base_ic × (最近N段正IC比例)\n")
        fh.write(" 硬过滤: 只保留最近3段都正IC的事件\n")
        fh.write("=" * 100 + "\n\n")

        fh.write("=" * 100 + "\n")
        fh.write(" Part A: 回测 (T+2/T+3/T+4/T+5)\n")
        fh.write("=" * 100 + "\n\n")

        fh.write("-" * 100 + "\n")
        fh.write(f" 1. 训练段汇总 ({len(train_segs)} 段)\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'variant':<36} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'T+3 win%':>10} {'T+3 cum%':>10}\n")
        fh.write("-" * 100 + "\n")
        for variant in VARIANTS:
            means = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in train_segs]) for n in HOLD_DAYS]
            win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in train_segs])
            cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in train_segs])
            fh.write(f"{variant:<36} {fmt_pct(means[0]):>10} {fmt_pct(means[1]):>10} "
                     f"{fmt_pct(means[2]):>10} {fmt_pct(means[3]):>10} {win3:>9.2f}% {fmt_pct(cum3):>10}\n")
        fh.write("\n")

        fh.write("-" * 100 + "\n")
        fh.write(f" 2. OOS 段汇总 ({len(oos_segs)} 段) — 核心\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'variant':<36} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'T+3 win%':>10} {'T+3 cum%':>10}\n")
        fh.write("-" * 100 + "\n")
        oos_summary = {}
        for variant in VARIANTS:
            means = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in oos_segs]) for n in HOLD_DAYS]
            win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
            cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in oos_segs])
            oos_summary[variant] = {"t3_mean": means[1], "t3_win": win3, "t3_cum": cum3}
            fh.write(f"{variant:<36} {fmt_pct(means[0]):>10} {fmt_pct(means[1]):>10} "
                     f"{fmt_pct(means[2]):>10} {fmt_pct(means[3]):>10} {win3:>9.2f}% {fmt_pct(cum3):>10}\n")
        fh.write("\n")

        fh.write("-" * 100 + "\n")
        fh.write(" 3. OOS 每段详细 (T+3)\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'seg_id':<20} {'variant':<36} {'mean':>10} {'win%':>8} {'cum%':>10} {'count':>8}\n")
        fh.write("-" * 100 + "\n")
        for seg in oos_segs:
            seg_id = seg["seg_id"]
            for variant in VARIANTS:
                s = results[variant][seg_id][PRIMARY_N]
                fh.write(f"{seg_id:<20} {variant:<36} {fmt_pct(s['mean']):>10} "
                         f"{s['win_rate']:>7.2f}% {fmt_pct(s['cum']):>10} {s['count']:>8}\n")
            fh.write("\n")

        fh.write("-" * 100 + "\n")
        fh.write(" 4. OOS T+3 核心对比 (按 mean 降序)\n")
        fh.write("-" * 100 + "\n")
        sorted_v = sorted(oos_summary.items(), key=lambda x: -x[1]["t3_mean"])
        fh.write(f"{'rank':<6} {'variant':<36} {'mean':>10} {'win%':>10} {'cum%':>10}\n")
        fh.write("-" * 100 + "\n")
        for i, (variant, s) in enumerate(sorted_v, 1):
            fh.write(f"{i:<6} {variant:<36} {fmt_pct(s['t3_mean']):>10} "
                     f"{s['t3_win']:>9.2f}% {fmt_pct(s['t3_cum']):>10}\n")
        fh.write("\n")

        fh.write("=" * 100 + "\n")
        fh.write(" Part B: 验证\n")
        fh.write("=" * 100 + "\n\n")

        random_t3 = oos_summary.get("rmn2_random_fixed", {}).get("t3_mean", 0)
        passed = 0

        fh.write("-" * 100 + "\n")
        fh.write(f" 检验 1: OOS 正收益 (T+3 mean > 0 且 > random_fixed={fmt_pct(random_t3)})\n")
        fh.write("-" * 100 + "\n")
        for variant in ["rmn2_log_min_n3_stab3", "rmn2_log_min_n3_stab2",
                         "rmn2_log_min_n3_hard_stab3", "rmn2_log_min_n3_l11"]:
            t3 = oos_summary[variant]["t3_mean"]
            ok = (t3 > 0) and (t3 > random_t3)
            fh.write(f"  {variant:<36} T+3={fmt_pct(t3):>10}  >0={t3 > 0}  "
                     f">random={t3 > random_t3}  {'✓' if ok else '✗'}\n")
        best_combo = max([oos_summary[v]["t3_mean"] for v in
                          ["rmn2_log_min_n3_stab3", "rmn2_log_min_n3_stab2",
                           "rmn2_log_min_n3_hard_stab3", "rmn2_log_min_n3_l11"]])
        if best_combo > 0 and best_combo > random_t3:
            passed += 1
            fh.write(f"  → 通过\n")
        else:
            fh.write(f"  → 未通过\n")
        fh.write("\n")

        fh.write("-" * 100 + "\n")
        fh.write(" 检验 2: OOS 胜率 > 45%\n")
        fh.write("-" * 100 + "\n")
        best_variant = max(oos_summary.items(), key=lambda x: x[1]["t3_mean"])[0]
        best_win = oos_summary[best_variant]["t3_win"]
        ok = best_win > 45
        fh.write(f"  最优: {best_variant}  win={best_win:.2f}%  {'✓' if ok else '✗'}\n")
        if ok:
            passed += 1
            fh.write(f"  → 通过\n")
        else:
            fh.write(f"  → 未通过\n")
        fh.write("\n")

        fh.write("-" * 100 + "\n")
        fh.write(" 检验 3: 过拟合间隙 < 0.3%\n")
        fh.write("-" * 100 + "\n")
        overfit_ok = True
        for variant in VARIANTS:
            train_t3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["mean"] for s in train_segs])
            oos_t3 = oos_summary[variant]["t3_mean"]
            gap = abs(train_t3 - oos_t3)
            ok = gap < 0.3
            if not ok:
                overfit_ok = False
            fh.write(f"  {variant:<36} train={fmt_pct(train_t3):>10}  oos={fmt_pct(oos_t3):>10}  "
                     f"gap={gap:.4f}%  {'✓' if ok else '✗'}\n")
        if overfit_ok:
            passed += 1
            fh.write(f"  → 通过\n")
        else:
            fh.write(f"  → 未通过\n")
        fh.write("\n")

        fh.write("=" * 100 + "\n")
        fh.write(f" 验证总结: {passed}/3 通过\n")
        fh.write("=" * 100 + "\n\n")

        fh.write("=" * 100 + "\n")
        fh.write(" Part C: 全版本对比\n")
        fh.write("=" * 100 + "\n\n")

        all_versions = {
            "v3": {"rmn2_soft_pos": +0.217},
            "v5": {"rmn2_combo_l1": +0.270},
            "v6": {"rmn2_boost_log": +0.284},
            "v8": {"rmn2_log_min_n2": +0.289},
            "v9": {"rmn2_log_min_n3": +0.309},
            "v12": {"rmn2_log_min_n3_det": +0.303},
            "v13": {"rmn2_log_min_n3_l11": +0.305},
            "v15": {},
        }
        for variant, s in oos_summary.items():
            all_versions["v15"][variant] = s["t3_mean"]

        fh.write(f"{'version':<8} {'variant':<38} {'OOS T+3':>10}\n")
        fh.write("-" * 60 + "\n")
        for ver, variants in all_versions.items():
            for v, t3 in variants.items():
                fh.write(f"{ver:<8} {v:<38} {fmt_pct(t3):>10}\n")
            fh.write("-" * 60 + "\n")

        best_overall = max(
            [(v, t3) for ver_variants in all_versions.values()
             for v, t3 in ver_variants.items() if "random" not in v],
            key=lambda x: x[1]
        )
        fh.write(f"\n 全局最优: {best_overall[0]} = {fmt_pct(best_overall[1])}\n")

        fh.write("\n" + "=" * 100 + "\n")
        fh.write(" 关键分析\n")
        fh.write("=" * 100 + "\n")
        t_l11 = oos_summary.get("rmn2_log_min_n3_l11", {}).get("t3_mean", 0)
        t_stab3 = oos_summary.get("rmn2_log_min_n3_stab3", {}).get("t3_mean", 0)
        t_stab2 = oos_summary.get("rmn2_log_min_n3_stab2", {}).get("t3_mean", 0)
        t_hard3 = oos_summary.get("rmn2_log_min_n3_hard_stab3", {}).get("t3_mean", 0)
        fh.write(f" 1. 稳定性软加权 vs baseline:\n")
        fh.write(f"    baseline (λ=1.1):     {fmt_pct(t_l11)}\n")
        fh.write(f"    stab3 (3段软加权):    {fmt_pct(t_stab3)}\n")
        fh.write(f"    stab2 (2段软加权):    {fmt_pct(t_stab2)}\n")
        fh.write(f" 2. 硬过滤 vs 软加权:\n")
        fh.write(f"    hard_stab3 (3段都正): {fmt_pct(t_hard3)}\n")
        fh.write(f"    stab3 (3段软加权):    {fmt_pct(t_stab3)}\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段28: RMN v2 Stability Explore — IC稳定性软加权")
    print("=" * 70)

    segs = load_segments()
    close_df = load_close_matrix()
    ic_matrix = load_ic_matrix()
    print(f"IC 矩阵: {ic_matrix.height} events × {len(segs)} segments")

    print(f"\n[Phase A] 生成 stability explore top20...")
    generate_top20(segs, ic_matrix, close_df)

    print(f"\n[Phase B] 回测 (预计算 close_with_idx)...")
    print("  预计算 close_with_idx...")
    close_with_idx, trading_dates, target_maps, close_lookups = precompute_close_idx(close_df)
    print(f"  完成: {len(trading_dates)} trading dates")

    results = {v: {} for v in VARIANTS}
    for seg in segs:
        seg_id = seg["seg_id"]
        for variant in VARIANTS:
            top20 = load_top20(variant, seg_id)
            if top20.is_empty():
                results[variant][seg_id] = {n: {"mean": 0, "median": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS}
                continue
            profits = compute_profits_fast(top20, close_with_idx, trading_dates, target_maps, close_lookups)
            seg_stats = {}
            for n in HOLD_DAYS:
                seg_stats[n] = stats_for(profits, n)
            results[variant][seg_id] = seg_stats
            del profits
        gc.collect()
        print(f"  {seg_id} done")

    print(f"\n[Phase C] 写报告...")
    write_report(results, segs)

    print("=" * 70)
    print(" 阶段28完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
