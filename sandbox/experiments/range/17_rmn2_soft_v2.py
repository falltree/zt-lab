"""阶段17: RMN v2 Soft Combo v2 — IC Decay + Stability Filter + Fallback

v3 (Script 16) 突破: rmn2_soft_pos OOS T+3 = +0.217%, 全局最优.
但存在 2 个问题:
  1. Walkforward IC 仅用前一段 → 噪声大, 方向不稳定
  2. 2014 段 IC=0 → 1710 段 walkforward IC=0 → 无选股 (train 段缺失)
  3. 过拟合间隙 0.36% (train=-0.143%, oos=+0.217%) — OOS 远好于 train

本脚本 3 项优化:
  1. IC Decay: 用最近 3 段 IC 加权平均 (0.5/0.3/0.2) 替代单段 → 更稳定
  2. Fallback: 前段 IC=0 时用 avg_ic_train → 修复 1710 段
  3. Stability Filter: 仅用方向稳定事件 (n_pos_train≥5 或 ≤5)

4 变体:
  rmn2_soft_decay_pos: 全部事件 + IC decay + soft_pos (IC>0) + fallback
  rmn2_soft_stable14:  14 稳定事件 (7正+7负) + IC decay + fallback (双向)
  rmn2_soft_stable7:   7 稳定正事件 + IC decay + fallback (仅正)
  rmn2_random:         基线

输入:
  range_rmn2_single_ic_matrix.parquet (100 × 14 IC 矩阵, Script 16 缓存)
  range_rmn2_screened_singles.parquet
  range_rmn2_events_{train,oos}.parquet
  range_close_matrix.parquet

输出:
  range_rmn2_soft_v2_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import random
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N = 20

VARIANTS = ["rmn2_soft_decay_pos", "rmn2_soft_stable14", "rmn2_soft_stable7", "rmn2_random"]

# IC Decay 权重 (最近 3 段)
DECAY_WEIGHTS = [0.5, 0.3, 0.2]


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


# ============== IC Decay Walkforward ==============

def build_decay_walkforward_ic(segs: list, ic_matrix: pl.DataFrame,
                                event_names: list) -> dict:
    """构建 IC decay walkforward 权重

    对每段, 用最近 3 段 (含前段) 的 IC 加权平均:
      weights = [0.5, 0.3, 0.2] (最近的权重最大)
    若前段 IC=0 (2014段), 跳过取更早的段
    若所有前段 IC=0, 用 avg_ic_train fallback
    第一段用 avg_ic_train

    Returns: {seg_id: {event_name: ic_weight}}
    """
    seg_order = [s["seg_id"] for s in segs]
    seg_idx_map = {s["seg_id"]: i for i, s in enumerate(segs)}

    # 预构建 event -> {seg_id: ic} 映射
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
            # 第一段: 用 avg_ic_train
            for ev in event_names:
                wf[ev] = ic_lookup[ev]["avg_ic_train"]
        else:
            # 收集最近 3 段的非零 IC
            for ev in event_names:
                ics = []
                for j in range(i - 1, -1, -1):
                    prev_seg = seg_order[j]
                    ic_val = ic_lookup[ev][prev_seg]
                    if abs(ic_val) > 1e-8:
                        ics.append(ic_val)
                    if len(ics) >= 3:
                        break

                if not ics:
                    # 所有前段 IC=0, 用 avg_ic_train fallback
                    wf[ev] = ic_lookup[ev]["avg_ic_train"]
                else:
                    # 加权平均
                    w = DECAY_WEIGHTS[:len(ics)]
                    total_w = sum(w)
                    w = [x / total_w for x in w]
                    wf[ev] = sum(w[k] * ics[k] for k in range(len(ics)))

        walkforward_ic[seg_id] = wf

    return walkforward_ic


# ============== Soft Scoring ==============

def compute_soft_alpha(events_df: pl.DataFrame, event_names: list,
                       ic_map: dict, positive_only: bool = False) -> pl.DataFrame:
    """Soft scoring: alpha_score = Σ(ic × event_triggered)"""
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64}
    if not event_names or events_df.is_empty():
        return pl.DataFrame(schema=schema)

    if positive_only:
        event_names = [e for e in event_names if ic_map.get(e, 0) > 0]

    if not event_names:
        return pl.DataFrame(schema=schema)

    events_filtered = events_df.filter(pl.col("event_name").is_in(event_names))
    if events_filtered.is_empty():
        return pl.DataFrame(schema=schema)

    weighted_parts = []
    for ev_name in event_names:
        ic = ic_map.get(ev_name, 0.0)
        if abs(ic) < 1e-8:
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
        pl.col("_contribution").sum().alias("alpha_score")
    )
    return alpha


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame,
                  top_n: int = 20, positive_only: bool = False) -> pl.DataFrame:
    """按 alpha_score 排序选 TOP N"""
    if alpha_df.is_empty():
        return pl.DataFrame()

    alpha_full = all_pairs.join(alpha_df, on=["date", "code"], how="left").fill_null(0)

    if positive_only:
        # 仅选 alpha_score > 0 的股票
        candidates = alpha_full.filter(pl.col("alpha_score") > 0)
    else:
        candidates = alpha_full.filter(pl.col("alpha_score") != 0)

    if candidates.is_empty():
        return pl.DataFrame()

    return (
        candidates
        .sort(["date", "alpha_score"], descending=[False, True])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .with_columns(pl.int_range(1, pl.len() + 1).over("date").alias("rank"))
        .rename({"code": "symbol"})
        .select(["date", "symbol", "rank", "alpha_score"])
    )


def select_random(all_pairs: pl.DataFrame, top_n: int, seed_fn) -> pl.DataFrame:
    if all_pairs.is_empty():
        return pl.DataFrame()
    parts = []
    for d in all_pairs["date"].unique().sort().to_list():
        seed = seed_fn(d)
        rng = random.Random(seed)
        day_df = all_pairs.filter(pl.col("date") == d)
        codes = day_df["code"].to_list()
        if not codes:
            continue
        n_select = min(top_n, len(codes))
        selected = rng.sample(codes, n_select)
        for rank, sym in enumerate(selected, 1):
            parts.append({"date": d, "symbol": sym, "rank": rank, "alpha_score": 0.0})
    if not parts:
        return pl.DataFrame()
    return pl.DataFrame(parts)


# ============== 生成 Top20 ==============

def generate_top20(segs: list, ic_matrix: pl.DataFrame, close_df: pl.DataFrame):
    print(f"\n生成 soft v2 top20: {VARIANTS}")

    all_events = ic_matrix.select("event_name").to_series().to_list()

    # 稳定正事件: n_pos_train ≥ 5 AND avg_ic_train > 0
    stable_pos = ic_matrix.filter(
        (pl.col("n_pos_train") >= 5) & (pl.col("avg_ic_train") > 0)
    ).select("event_name").to_series().to_list()
    print(f"  稳定正事件 (n+train≥5, avg>0): {len(stable_pos)}")

    # 稳定事件 (正+负): n_pos_train ≥ 6 OR n_pos_train ≤ 4 (方向一致)
    stable_14 = ic_matrix.filter(
        (pl.col("n_pos_train") >= 6) | (pl.col("n_pos_train") <= 4)
    ).select("event_name").to_series().to_list()
    print(f"  稳定事件 (n+train≥6 OR ≤4): {len(stable_14)}")

    # 构建 IC decay walkforward
    wf_ic_all = build_decay_walkforward_ic(segs, ic_matrix, all_events)
    wf_ic_stable14 = build_decay_walkforward_ic(segs, ic_matrix, stable_14)
    wf_ic_stable7 = build_decay_walkforward_ic(segs, ic_matrix, stable_pos)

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

        wf_all = wf_ic_all.get(seg_id, {})
        wf_s14 = wf_ic_stable14.get(seg_id, {})
        wf_s7 = wf_ic_stable7.get(seg_id, {})

        # 1. rmn2_soft_decay_pos: 全部事件 + IC decay + soft_pos
        alpha_dp = compute_soft_alpha(events, all_events, wf_all, positive_only=True)
        top20_dp = select_top_n(alpha_dp, all_pairs, TOP_N)
        path = RANGE_DIR / f"rmn2_soft_decay_pos_top20_{seg_id}.parquet"
        if not top20_dp.is_empty():
            top20_dp.write_parquet(str(path))
        print(f"    decay_pos: {len(top20_dp)} rows")

        # 2. rmn2_soft_stable14: 14 稳定事件 + IC decay (双向)
        alpha_s14 = compute_soft_alpha(events, stable_14, wf_s14, positive_only=False)
        top20_s14 = select_top_n(alpha_s14, all_pairs, TOP_N)
        path = RANGE_DIR / f"rmn2_soft_stable14_top20_{seg_id}.parquet"
        if not top20_s14.is_empty():
            top20_s14.write_parquet(str(path))
        print(f"    stable14: {len(top20_s14)} rows")

        # 3. rmn2_soft_stable7: 7 稳定正事件 + IC decay + soft_pos
        alpha_s7 = compute_soft_alpha(events, stable_pos, wf_s7, positive_only=True)
        top20_s7 = select_top_n(alpha_s7, all_pairs, TOP_N)
        path = RANGE_DIR / f"rmn2_soft_stable7_top20_{seg_id}.parquet"
        if not top20_s7.is_empty():
            top20_s7.write_parquet(str(path))
        print(f"    stable7: {len(top20_s7)} rows")

        # 4. rmn2_random
        rand_top20 = select_random(all_pairs, TOP_N, lambda d: 42 + hash(str(d)) % 1000)
        path = RANGE_DIR / f"rmn2_random_top20_{seg_id}.parquet"
        if not rand_top20.is_empty():
            rand_top20.write_parquet(str(path))
        print(f"    random: {len(rand_top20)} rows")

        del events, all_pairs
        gc.collect()


# ============== 回测 ==============

def compute_profits(top20_df: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
    if top20_df.is_empty():
        return pl.DataFrame()
    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    close_with_idx = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    df = top20_df.join(
        close_with_idx.select(["symbol", "date", "close", "didx"]),
        on=["symbol", "date"], how="inner",
    )
    for n in HOLD_DAYS:
        target_map = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
        df = df.join(target_map, on="didx", how="left")
        df = df.join(
            close_with_idx.select(["symbol", "date", "close"]).rename(
                {"date": "tdate", "close": f"cl_t{n}"}
            ),
            on=["symbol", "tdate"], how="left",
        )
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

def write_report(results: dict, segs: list, ic_matrix: pl.DataFrame):
    train_segs = [s for s in segs if s["split"] == "train"]
    oos_segs = [s for s in segs if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_soft_v2_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN v2 Soft Combo v2 报告 — IC Decay + Stability Filter + Fallback\n")
        fh.write(f" 4 变体: {', '.join(VARIANTS)}\n")
        fh.write("=" * 100 + "\n\n")

        # Part A: 事件分析
        fh.write("=" * 100 + "\n")
        fh.write(" Part A: 事件稳定性分析\n")
        fh.write("=" * 100 + "\n\n")

        stable_pos = ic_matrix.filter(
            (pl.col("n_pos_train") >= 5) & (pl.col("avg_ic_train") > 0)
        )
        stable_neg = ic_matrix.filter(
            (pl.col("n_pos_train") <= 5) & (pl.col("avg_ic_train") < 0)
        )
        fh.write(f"  稳定正事件 (n+train≥5, avg>0): {stable_pos.height}\n")
        for r in stable_pos.sort("avg_ic_train", descending=True).iter_rows(named=True):
            fh.write(f"    {r['event_name']:<45} train={r['avg_ic_train']:+.4f}  oos={r['avg_ic_oos']:+.4f}\n")
        fh.write(f"\n  稳定负事件 (n+train≤5, avg<0): {stable_neg.height}\n")
        for r in stable_neg.sort("avg_ic_train").iter_rows(named=True):
            fh.write(f"    {r['event_name']:<45} train={r['avg_ic_train']:+.4f}  oos={r['avg_ic_oos']:+.4f}\n")
        fh.write("\n")

        # Part B: 回测
        fh.write("=" * 100 + "\n")
        fh.write(" Part B: 回测 (T+2/T+3/T+4/T+5)\n")
        fh.write("=" * 100 + "\n\n")

        # 训练段
        fh.write("-" * 100 + "\n")
        fh.write(f" 1. 训练段汇总 ({len(train_segs)} 段)\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'variant':<25} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'T+3 win%':>10} {'T+3 cum%':>10}\n")
        fh.write("-" * 100 + "\n")
        for variant in VARIANTS:
            means = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in train_segs]) for n in HOLD_DAYS]
            win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in train_segs])
            cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in train_segs])
            fh.write(f"{variant:<25} {fmt_pct(means[0]):>10} {fmt_pct(means[1]):>10} "
                     f"{fmt_pct(means[2]):>10} {fmt_pct(means[3]):>10} {win3:>9.2f}% {fmt_pct(cum3):>10}\n")
        fh.write("\n")

        # OOS 段
        fh.write("-" * 100 + "\n")
        fh.write(f" 2. OOS 段汇总 ({len(oos_segs)} 段) — 核心\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'variant':<25} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'T+3 win%':>10} {'T+3 cum%':>10}\n")
        fh.write("-" * 100 + "\n")
        oos_summary = {}
        for variant in VARIANTS:
            means = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in oos_segs]) for n in HOLD_DAYS]
            win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
            cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in oos_segs])
            oos_summary[variant] = {"t3_mean": means[1], "t3_win": win3, "t3_cum": cum3,
                                    "t2_mean": means[0], "t4_mean": means[2], "t5_mean": means[3]}
            fh.write(f"{variant:<25} {fmt_pct(means[0]):>10} {fmt_pct(means[1]):>10} "
                     f"{fmt_pct(means[2]):>10} {fmt_pct(means[3]):>10} {win3:>9.2f}% {fmt_pct(cum3):>10}\n")
        fh.write("\n")

        # OOS 每段详细
        fh.write("-" * 100 + "\n")
        fh.write(" 3. OOS 每段详细 (T+3)\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"{'seg_id':<20} {'variant':<25} {'mean':>10} {'win%':>8} {'cum%':>10} {'count':>8}\n")
        fh.write("-" * 100 + "\n")
        for seg in oos_segs:
            seg_id = seg["seg_id"]
            for variant in VARIANTS:
                s = results[variant][seg_id][PRIMARY_N]
                fh.write(f"{seg_id:<20} {variant:<25} {fmt_pct(s['mean']):>10} "
                         f"{s['win_rate']:>7.2f}% {fmt_pct(s['cum']):>10} {s['count']:>8}\n")
            fh.write("\n")

        # OOS T+3 排名
        fh.write("-" * 100 + "\n")
        fh.write(" 4. OOS T+3 核心对比 (按 mean 降序)\n")
        fh.write("-" * 100 + "\n")
        sorted_v = sorted(oos_summary.items(), key=lambda x: -x[1]["t3_mean"])
        fh.write(f"{'rank':<6} {'variant':<25} {'mean':>10} {'win%':>10} {'cum%':>10}\n")
        fh.write("-" * 100 + "\n")
        for i, (variant, s) in enumerate(sorted_v, 1):
            fh.write(f"{i:<6} {variant:<25} {fmt_pct(s['t3_mean']):>10} "
                     f"{s['t3_win']:>9.2f}% {fmt_pct(s['t3_cum']):>10}\n")
        fh.write("\n")

        # Part C: 验证
        fh.write("=" * 100 + "\n")
        fh.write(" Part C: 验证\n")
        fh.write("=" * 100 + "\n\n")

        random_t3 = oos_summary.get("rmn2_random", {}).get("t3_mean", 0)
        passed = 0

        # 检验 1: OOS 正收益
        fh.write("-" * 100 + "\n")
        fh.write(f" 检验 1: OOS 正收益 (T+3 mean > 0 且 > random={fmt_pct(random_t3)})\n")
        fh.write("-" * 100 + "\n")
        for variant in ["rmn2_soft_decay_pos", "rmn2_soft_stable14", "rmn2_soft_stable7"]:
            t3 = oos_summary[variant]["t3_mean"]
            ok = (t3 > 0) and (t3 > random_t3)
            fh.write(f"  {variant:<25} T+3={fmt_pct(t3):>10}  >0={t3 > 0}  "
                     f">random={t3 > random_t3}  {'✓' if ok else '✗'}\n")
        best_combo = max([oos_summary[v]["t3_mean"] for v in
                          ["rmn2_soft_decay_pos", "rmn2_soft_stable14", "rmn2_soft_stable7"]])
        if best_combo > 0 and best_combo > random_t3:
            passed += 1
            fh.write(f"  → 通过\n")
        else:
            fh.write(f"  → 未通过\n")
        fh.write("\n")

        # 检验 2: 胜率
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

        # 检验 3: 过拟合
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
            fh.write(f"  {variant:<25} train={fmt_pct(train_t3):>10}  oos={fmt_pct(oos_t3):>10}  "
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

        # Part D: 全版本对比
        fh.write("=" * 100 + "\n")
        fh.write(" Part D: 全版本对比\n")
        fh.write("=" * 100 + "\n\n")

        all_versions = {
            "v1": {"rmn_best_family": -0.138, "rmn_ew": -0.153, "rmn_random": +0.045},
            "v2": {"rmn2_combo_top20": -0.261, "rmn2_l3_only": -0.149, "rmn2_random": -0.058},
            "v2.5": {"rmn2_walkforward": +0.003, "rmn2_stable_pos": -0.057, "rmn2_random": -0.068},
            "v3": {"rmn2_soft_pos": +0.217, "rmn2_soft_all": +0.206, "rmn2_random": -0.044},
            "v4": {},
        }
        for variant, s in oos_summary.items():
            all_versions["v4"][variant] = s["t3_mean"]

        fh.write(f"{'version':<8} {'variant':<25} {'OOS T+3':>10}\n")
        fh.write("-" * 50 + "\n")
        for ver, variants in all_versions.items():
            for v, t3 in variants.items():
                fh.write(f"{ver:<8} {v:<25} {fmt_pct(t3):>10}\n")
            fh.write("-" * 50 + "\n")

        # 全局最优
        best_overall = max(
            [(v, t3) for ver_variants in all_versions.values()
             for v, t3 in ver_variants.items() if "random" not in v],
            key=lambda x: x[1]
        )
        fh.write(f"\n 全局最优: {best_overall[0]} = {fmt_pct(best_overall[1])}\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段17: RMN v2 Soft Combo v2 — IC Decay + Stability + Fallback")
    print("=" * 70)

    segs = load_segments()
    close_df = load_close_matrix()
    ic_matrix = load_ic_matrix()
    print(f"IC 矩阵: {ic_matrix.height} events × {len(segs)} segments")

    # Phase A: 生成 top20
    print(f"\n[Phase A] 生成 soft v2 top20...")
    generate_top20(segs, ic_matrix, close_df)

    # Phase B: 回测
    print(f"\n[Phase B] 回测...")
    results = {v: {} for v in VARIANTS}
    for seg in segs:
        seg_id = seg["seg_id"]
        for variant in VARIANTS:
            top20 = load_top20(variant, seg_id)
            if top20.is_empty():
                results[variant][seg_id] = {n: {"mean": 0, "median": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS}
                continue
            profits = compute_profits(top20, close_df)
            seg_stats = {}
            for n in HOLD_DAYS:
                seg_stats[n] = stats_for(profits, n)
            results[variant][seg_id] = seg_stats
            del profits
        gc.collect()

    # Phase C: 报告
    print(f"\n[Phase C] 写报告...")
    write_report(results, segs, ic_matrix)

    print("=" * 70)
    print(" 阶段17完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
