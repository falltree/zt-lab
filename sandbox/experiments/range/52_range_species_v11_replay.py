"""阶段52: 生产版震荡物种 v1.1 (含 18 个结构事件) + 2022-2026 Replay

背景:
  Script 50 发现 18 个结构事件 (S_ 前缀) 与 33 个技术因子正交
  Script 51 验证: 结构事件 + 技术事件 OOS T+5 = +1.298% vs Baseline +1.267%
  Script 51 验证: 协同 bonus 反而伤害表现 (Synergy +0.372% << Combined +1.298%)
  → 决策: 将 18 个结构事件并入生产物种, 不使用协同 bonus

v1.1 升级内容:
  - 在 v1.0 (100 技术事件) 基础上新增 18 个结构事件 (S_ 前缀)
  - 事件总数: 100 → 118
  - K 值保持 70 (从 118 事件中选 top-70)
  - 其他配置不变 (alpha=0.2, min_n=3, lambda=0.5, TOP-N=10, t3dom)

冠军配置 (Locked, 与 v1.0 一致):
  K = 70, alpha = 0.2, min_n = 3, lambda = 0.5
  TOP-N = 10, 持仓 = T+5, 融合 = t3dom
  Regime: hs300_vol_20 >= 13.5

Replay 范围 (2022-2026, 5 段):
  range_202211  2022-11-25 ~ 2022-12-30  (25 天, train)
  range_202302  2023-02-27 ~ 2023-04-21  (39 天, oos)
  range_202305  2023-05-17 ~ 2023-06-21  (26 天, oos)
  range_202306  2023-06-26 ~ 2023-08-21  (40 天, oos)
  range_202510  2025-10-13 ~ 2025-11-12  (22 天, oos)

Walkforward IC (与 v1.0 一致):
  - seg i 用 seg i-1 的 t3dom 融合 IC 排名事件
  - seg 0 (range_201402) 用 pooled train 均值 IC
  - range_202211 用 range_202106 的 IC (前一段)
  - range_202302 用 range_202211 的 IC
  - range_202305 用 range_202302 的 IC
  - range_202306 用 range_202305 的 IC
  - range_202510 用 range_202306 的 IC

输出:
  range_species_v11_replay_report.txt       — Replay 报告 (T+2/T+3/T+5)
  range_species_v11_config.json             — v1.1 物种配置
  range_species_v11_top10_range_202510.parquet — 最新段 TOP-10 生产输出
  range_species_v11_baseline_replay.parquet — Baseline 详细回测数据
  range_species_v11_combined_replay.parquet — Combined 详细回测数据
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import json
import math
import os
import gc
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"

# ============== 物种配置 v1.1 ==============

SPECIES_CONFIG = {
    "name": "range_species_v1.1",
    "version": "1.1",
    "description": "震荡市场事件驱动物种 v1.1 — 100 技术事件 + 18 结构事件 + regime 过滤",
    "champion_config": {
        "K": 70,
        "alpha": 0.2,
        "min_n": 3,
        "lambda": 0.5,
        "top_n": 10,
        "hold_period": 5,
        "fusion": "t3dom",
        "fusion_weights": {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1},
    },
    "regime_filter": {
        "signal": "hs300_vol_20",
        "direction": ">=",
        "threshold": 13.5,
        "description": "HS300 20日年化波动率 >= 13.5%",
        "robust_range": [13.0, 14.5],
    },
    "n_tech_events": 100,
    "n_struct_events": 18,
    "n_total_events": 118,
    "ic_methodology": "inner_join_ordinal_rank",
    "walkforward": "previous_segment_ic",
    "hold_periods": [2, 3, 5],
    "primary_horizon": 5,
    "upgrade_notes": [
        "v1.0 → v1.1: 新增 18 个结构事件 (S_ 前缀, 来自 OHLCV 结构特征)",
        "Script 50 验证: 18 个结构事件来自未使用过的 18 个结构特征",
        "Script 51 验证: 协同 bonus 伤害表现, 不使用协同",
        "K 值保持 70 (从 118 事件中选 top-70, 而非 100 中选 70)",
    ],
}

# 冠军配置参数 (与 v1.0 一致)
K_VALUE = 70
ALPHA_VALUE = 0.2
MIN_N_VALUE = 3
LAMBDA_VALUE = 0.5
TOP_N = 10
HOLD_DAYS = [2, 3, 5]
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
REGIME_THRESHOLD = 13.5

# Replay 范围 (2022-2026)
REPLAY_SEG_IDS = ["range_202211", "range_202302", "range_202305", "range_202306", "range_202510"]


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


def load_existing_ic_matrix() -> pl.DataFrame:
    """100 技术事件的 IC 矩阵"""
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"))


def load_struct_ic_matrix() -> pl.DataFrame:
    """18 结构事件的 IC 矩阵"""
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"))


def load_screened_events() -> list:
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    return df.select("event_name").to_series().to_list()


def load_screened_struct_events() -> list:
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_screened.parquet"))
    return df.select("event_name").to_series().to_list()


def load_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


def load_struct_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_struct_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


def load_index_close(symbol_file: str) -> pl.DataFrame:
    path = os.path.join(TDX_INDEX_DIR, symbol_file)
    rows = []
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        lines = f.readlines()
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            d_str = parts[0].replace("/", "")
            d = date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]))
            close = float(parts[4])
            rows.append({"date": d, "close": close})
        except (ValueError, IndexError):
            continue
    df = pl.DataFrame(rows).sort("date")
    df = df.unique(subset=["date"], keep="last").sort("date")
    return df


def compute_hs300_vol_20(target_date: date) -> float:
    hs300 = load_index_close("SH#000300.txt")
    pre_data = hs300.filter(pl.col("date") < target_date).tail(60)
    if len(pre_data) < 20:
        return 0.0
    closes = pre_data["close"].to_list()
    rets = np.diff(closes) / closes[:-1]
    if len(rets) < 20:
        return 0.0
    return float(np.std(rets[-20:]) * np.sqrt(252) * 100)


# ============== Walkforward IC + 事件排序 ==============

def fuse_ic(ic_dict: dict) -> float:
    return (FUSION_WEIGHTS["t2"] * ic_dict["ic_t2"]
            + FUSION_WEIGHTS["t3"] * ic_dict["ic_t3"]
            + FUSION_WEIGHTS["t4"] * ic_dict["ic_t4"]
            + FUSION_WEIGHTS["t5"] * ic_dict["ic_t5"])


def build_ic_lookup(ic_matrix: pl.DataFrame) -> dict:
    ic_lookup = {}
    for row in ic_matrix.iter_rows(named=True):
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


def build_walkforward_ic(segs: list, ic_lookup: dict, event_names: list) -> dict:
    """seg i 用 seg i-1 的 IC; seg 0 用 pooled train 均值 IC"""
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
    avg_ic_train = compute_avg_ic_train(ic_lookup, event_names, train_seg_ids)

    walkforward_ic = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        wf = {}
        if i == 0:
            for ev in event_names:
                wf[ev] = fuse_ic(avg_ic_train[ev])
        else:
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                if ev in ic_lookup and prev_seg in ic_lookup[ev]:
                    fused = fuse_ic(ic_lookup[ev][prev_seg])
                    if abs(fused) < 1e-8:
                        fused = fuse_ic(avg_ic_train[ev])
                else:
                    fused = fuse_ic(avg_ic_train[ev])
                wf[ev] = fused
        walkforward_ic[seg_id] = wf
    return walkforward_ic


def compute_ic_alpha_weights(ic_map: dict, top_k_events: list, alpha: float) -> dict:
    pos_events = [e for e in top_k_events if ic_map.get(e, 0) > 0]
    if not pos_events:
        return {}
    if alpha < 1e-8:
        return {e: 1.0 for e in pos_events}
    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


# ============== Alpha 评分 ==============

def compute_alpha_score(events_df: pl.DataFrame, weight_map: dict,
                        min_n: int, lam: float) -> pl.DataFrame:
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64,
              "alpha_boosted": pl.Float64, "n_events": pl.Int32}
    if not weight_map or events_df.is_empty():
        return pl.DataFrame(schema=schema)

    pos_events = list(weight_map.keys())
    events_filtered = events_df.filter(pl.col("event_name").is_in(pos_events))
    if events_filtered.is_empty():
        return pl.DataFrame(schema=schema)

    weight_df = pl.DataFrame({
        "event_name": pos_events,
        "_weight": [weight_map[e] for e in pos_events],
    })
    contrib = events_filtered.join(weight_df, on="event_name", how="inner")
    if contrib.is_empty():
        return pl.DataFrame(schema=schema)

    alpha = contrib.group_by(["date", "code"]).agg(
        pl.col("_weight").sum().alias("alpha_score"),
        pl.len().alias("n_events"),
    )

    n_f = pl.col("n_events").cast(pl.Float64)
    boost_factor = 1.0 + lam * n_f.log() / math.log(2)
    alpha = alpha.with_columns(
        (pl.col("alpha_score") * boost_factor).alias("alpha_boosted")
    )
    alpha = alpha.filter(pl.col("n_events") >= min_n)
    return alpha.select(["date", "code", "alpha_score", "alpha_boosted", "n_events"])


# ============== Close + 回测辅助 ==============

def build_close_lookup(close_matrix: pl.DataFrame):
    trading_dates = sorted(close_matrix["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    close_with_idx = close_matrix.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    target_maps = {}
    close_lookups = {}
    for n in HOLD_DAYS:
        target_maps[n] = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
        close_lookups[n] = close_with_idx.select(["symbol", "date", "close"]).rename(
            {"date": "tdate", "close": f"cl_t{n}"}
        )
    return close_with_idx, trading_dates, target_maps, close_lookups


def compute_profits_multi(topn_df, close_with_idx, trading_dates, target_maps, close_lookups):
    if topn_df.is_empty():
        return pl.DataFrame()
    df = topn_df.join(
        close_with_idx.select(["symbol", "date", "close", "didx"]),
        on=["symbol", "date"], how="inner",
    )
    if df.is_empty():
        return pl.DataFrame()
    for n in HOLD_DAYS:
        df = df.join(target_maps[n], on="didx", how="left")
        df = df.join(close_lookups[n], on=["symbol", "tdate"], how="left")
        df = df.with_columns(
            ((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias(f"ret_t{n}")
        )
        df = df.drop(["tdidx", "tdate", f"cl_t{n}"])
    return df.drop(["close", "didx"])


def stats_for(df: pl.DataFrame, n: int) -> dict:
    col = f"ret_t{n}"
    if df.is_empty() or col not in df.columns:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    median = float(np.median(vals))
    daily = valid.group_by("date").agg(pl.col(col).mean().alias("dr")).sort("date")
    rets = daily["dr"].to_list()
    cum = 1.0
    for r in rets:
        cum *= (1.0 + r / 100.0)
    return {
        "mean": sum(vals) / len(vals),
        "median": median,
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
        "cum": (cum - 1.0) * 100.0,
    }


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame, top_n: int = TOP_N):
    if alpha_df.is_empty():
        return pl.DataFrame()
    alpha_full = all_pairs.join(
        alpha_df.select(["date", "code", "alpha_boosted"]).rename({"alpha_boosted": "final_score"}),
        on=["date", "code"], how="left"
    ).fill_null(0)
    candidates = alpha_full.filter(pl.col("final_score") > 0)
    if candidates.is_empty():
        return pl.DataFrame()
    return (
        candidates
        .sort(["date", "final_score", "code"], descending=[False, True, False])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .rename({"code": "symbol"})
        .select(["date", "symbol", "final_score"])
    )


def get_seg_pairs(close_with_idx: pl.DataFrame, seg: dict) -> pl.DataFrame:
    return (
        close_with_idx.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        )
        .select(["symbol", "date"]).rename({"symbol": "code"})
        .unique(subset=["date", "code"])
    )


# ============== 回测 ==============

def backtest_replay(segs: list, replay_seg_ids: list, event_names: list,
                    ic_lookup: dict, close_with_idx, trading_dates,
                    target_maps, close_lookups,
                    existing_events_lookup, struct_events_lookup,
                    use_struct: bool, label: str = "") -> dict:
    """回测 replay 段

    use_struct: 是否包含 18 个结构事件
    """
    walkforward_ic = build_walkforward_ic(segs, ic_lookup, event_names)

    seg_results = []
    for seg in segs:
        seg_id = seg["seg_id"]
        if seg_id not in replay_seg_ids:
            continue

        split = seg["split"]
        hs300_vol = compute_hs300_vol_20(seg["start"])
        regime_active = hs300_vol >= REGIME_THRESHOLD

        if not regime_active:
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "start": seg["start"].isoformat(), "end": seg["end"].isoformat(),
                "regime_active": False, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0.0, "median": 0.0, "win_rate": 0.0,
                              "count": 0, "cum": 0.0} for n in HOLD_DAYS},
                "topn_df": pl.DataFrame(),
            })
            print(f"  [{label}] [{seg_id}] vol={hs300_vol:.2f}% regime=OFF, 跳过")
            continue

        existing_ev = existing_events_lookup.get(seg_id, pl.DataFrame())
        struct_ev = struct_events_lookup.get(seg_id, pl.DataFrame()) if use_struct else pl.DataFrame()

        ev_parts = []
        if not existing_ev.is_empty():
            ev_parts.append(existing_ev)
        if not struct_ev.is_empty():
            ev_parts.append(struct_ev)
        if not ev_parts:
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "start": seg["start"].isoformat(), "end": seg["end"].isoformat(),
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0.0, "median": 0.0, "win_rate": 0.0,
                              "count": 0, "cum": 0.0} for n in HOLD_DAYS},
                "topn_df": pl.DataFrame(),
            })
            continue

        events = pl.concat(ev_parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])

        ic_map = walkforward_ic[seg_id]
        ranked = sorted(event_names, key=lambda e: ic_map.get(e, 0), reverse=True)
        top_k_events = ranked[:K_VALUE]
        weight_map = compute_ic_alpha_weights(ic_map, top_k_events, ALPHA_VALUE)

        if not weight_map:
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "start": seg["start"].isoformat(), "end": seg["end"].isoformat(),
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0.0, "median": 0.0, "win_rate": 0.0,
                              "count": 0, "cum": 0.0} for n in HOLD_DAYS},
                "topn_df": pl.DataFrame(),
            })
            continue

        alpha_df = compute_alpha_score(events, weight_map, MIN_N_VALUE, LAMBDA_VALUE)
        if alpha_df.is_empty():
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "start": seg["start"].isoformat(), "end": seg["end"].isoformat(),
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0.0, "median": 0.0, "win_rate": 0.0,
                              "count": 0, "cum": 0.0} for n in HOLD_DAYS},
                "topn_df": pl.DataFrame(),
            })
            continue

        alpha_df = alpha_df.with_columns(
            pl.col("alpha_boosted").alias("final_score")
        ).select(["date", "code", "final_score", "n_events", "alpha_score", "alpha_boosted"])

        seg_pairs = get_seg_pairs(close_with_idx, seg)
        topn_df = select_top_n(alpha_df, seg_pairs, TOP_N)

        if topn_df.is_empty():
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "start": seg["start"].isoformat(), "end": seg["end"].isoformat(),
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0.0, "median": 0.0, "win_rate": 0.0,
                              "count": 0, "cum": 0.0} for n in HOLD_DAYS},
                "topn_df": pl.DataFrame(),
            })
            continue

        profits = compute_profits_multi(topn_df, close_with_idx, trading_dates,
                                         target_maps, close_lookups)
        seg_stats = {n: stats_for(profits, n) for n in HOLD_DAYS}

        seg_results.append({
            "seg_id": seg_id, "split": split,
            "start": seg["start"].isoformat(), "end": seg["end"].isoformat(),
            "regime_active": True, "hs300_vol": hs300_vol,
            "stats": seg_stats,
            "topn_df": topn_df,
        })

        t2, t3, t5 = seg_stats[2]["mean"], seg_stats[3]["mean"], seg_stats[5]["mean"]
        n_trades = seg_stats[5]["count"]
        cum5 = seg_stats[5]["cum"]
        print(f"  [{label}] [{seg_id}] vol={hs300_vol:.2f}% "
              f"T+2={t2:+.3f}% T+3={t3:+.3f}% T+5={t5:+.3f}% "
              f"cum_T5={cum5:+.2f}% n={n_trades}")

    return {"segments": seg_results}


# ============== 报告 ==============

def write_report(baseline_result, combined_result, replay_seg_ids):
    report_path = RANGE_DIR / "range_species_v11_replay_report.txt"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" 阶段52: 生产版震荡物种 v1.1 (含 18 个结构事件) — 2022-2026 Replay 报告\n")
        fh.write("=" * 110 + "\n\n")

        fh.write("一、v1.1 升级说明\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  v1.0 → v1.1: 新增 18 个结构事件 (S_ 前缀, 来自 OHLCV 结构特征)\n")
        fh.write(f"  事件总数: 100 (技术) + 18 (结构) = 118\n")
        fh.write(f"  K 值: 70 (从 118 事件中选 top-70, walkforward IC 排序)\n")
        fh.write(f"  其他配置: alpha=0.2, min_n=3, lambda=0.5, TOP-N=10, t3dom\n")
        fh.write(f"  Regime: hs300_vol_20 >= 13.5\n\n")

        fh.write(f"  18 个结构事件 (Script 50 筛选通过):\n")
        struct_event_names = load_screened_struct_events()
        for ev in struct_event_names:
            fh.write(f"    - {ev}\n")
        fh.write("\n")

        fh.write(f"  协同效应决策 (Script 51):\n")
        fh.write(f"    - Baseline OOS T+5 = +1.267%\n")
        fh.write(f"    - Combined OOS T+5 = +1.298% (+0.031%)\n")
        fh.write(f"    - Synergy OOS T+5  = +0.372% (-0.926%, 显著负向)\n")
        fh.write(f"    - 决策: 不使用协同 bonus, 仅并入 18 个结构事件\n\n")

        fh.write("二、Replay 范围 (2022-2026, 5 段)\n")
        fh.write("-" * 80 + "\n")
        segs = load_segments()
        for seg in segs:
            if seg["seg_id"] in replay_seg_ids:
                fh.write(f"  {seg['seg_id']:20s}  {seg['start']} ~ {seg['end']}  "
                         f"split={seg['split']}\n")
        fh.write("\n")

        fh.write("三、Walkforward IC 链 (seg i 用 seg i-1 的 IC)\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  range_202211 ← range_202106 (前一段 train)\n")
        fh.write(f"  range_202302 ← range_202211\n")
        fh.write(f"  range_202305 ← range_202302\n")
        fh.write(f"  range_202306 ← range_202305\n")
        fh.write(f"  range_202510 ← range_202306\n")
        fh.write(f"  range_201402 (seg 0) ← pooled train 均值 IC\n\n")

        # 三、详细回测结果
        for label, result in [("Baseline (100 技术事件, v1.0)", baseline_result),
                               ("Combined (100+18 结构事件, v1.1)", combined_result)]:
            fh.write(f"四、{label} — 详细回测\n")
            fh.write("-" * 80 + "\n")
            seg_results = result["segments"]
            fh.write(f"  {'seg_id':20s} {'regime':>6s} {'vol':>7s}  "
                     f"{'T+2':>9s} {'T+3':>9s} {'T+5':>9s}  "
                     f"{'win_T2':>7s} {'win_T3':>7s} {'win_T5':>7s}  "
                     f"{'cum_T5':>9s} {'n_trades':>9s}\n")
            fh.write("  " + "-" * 115 + "\n")

            for s in seg_results:
                reg = "ON" if s["regime_active"] else "OFF"
                st = s["stats"]
                if s["regime_active"]:
                    fh.write(f"  {s['seg_id']:20s} {reg:>6s} {s['hs300_vol']:6.2f}%  "
                             f"{st[2]['mean']:+8.3f}% {st[3]['mean']:+8.3f}% {st[5]['mean']:+8.3f}%  "
                             f"{st[2]['win_rate']:6.1f}% {st[3]['win_rate']:6.1f}% {st[5]['win_rate']:6.1f}%  "
                             f"{st[5]['cum']:+8.2f}% {st[5]['count']:9d}\n")
                else:
                    fh.write(f"  {s['seg_id']:20s} {reg:>6s} {s['hs300_vol']:6.2f}%  "
                             f"{'N/A':>9s} {'N/A':>9s} {'N/A':>9s}  "
                             f"{'N/A':>7s} {'N/A':>7s} {'N/A':>7s}  "
                             f"{'N/A':>9s} {0:9d}\n")

            active = [s for s in seg_results if s["regime_active"]]
            if active:
                t2_mean = np.mean([s["stats"][2]["mean"] for s in active])
                t3_mean = np.mean([s["stats"][3]["mean"] for s in active])
                t5_mean = np.mean([s["stats"][5]["mean"] for s in active])
                t2_win = np.mean([s["stats"][2]["win_rate"] for s in active])
                t3_win = np.mean([s["stats"][3]["win_rate"] for s in active])
                t5_win = np.mean([s["stats"][5]["win_rate"] for s in active])
                cum5_sum = sum(s["stats"][5]["cum"] for s in active)
                n_total = sum(s["stats"][5]["count"] for s in active)
                pos_t5 = sum(1 for s in active if s["stats"][5]["mean"] > 0)
                fh.write("  " + "-" * 115 + "\n")
                fh.write(f"  {'REGIME-ON 均值':20s} {'':>6s} {'':>7s}  "
                         f"{t2_mean:+8.3f}% {t3_mean:+8.3f}% {t5_mean:+8.3f}%  "
                         f"{t2_win:6.1f}% {t3_win:6.1f}% {t5_win:6.1f}%  "
                         f"{cum5_sum:+8.2f}% {n_total:9d}\n")
                fh.write(f"  正段率 (T+5 > 0): {pos_t5}/{len(active)}\n")
            fh.write("\n")

        # 改善对比
        base_active = [s for s in baseline_result["segments"] if s["regime_active"]]
        comb_active = [s for s in combined_result["segments"] if s["regime_active"]]
        if base_active and comb_active:
            fh.write("五、v1.1 vs v1.0 改善对比\n")
            fh.write("-" * 80 + "\n")
            fh.write(f"  {'seg_id':20s}  "
                     f"{'v1.0 T+2':>9s} {'v1.1 T+2':>9s} {'ΔT+2':>8s}  "
                     f"{'v1.0 T+3':>9s} {'v1.1 T+3':>9s} {'ΔT+3':>8s}  "
                     f"{'v1.0 T+5':>9s} {'v1.1 T+5':>9s} {'ΔT+5':>8s}\n")
            fh.write("  " + "-" * 110 + "\n")
            for b, c in zip(base_active, comb_active):
                if b["seg_id"] != c["seg_id"]:
                    continue
                b2, b3, b5 = b["stats"][2]["mean"], b["stats"][3]["mean"], b["stats"][5]["mean"]
                c2, c3, c5 = c["stats"][2]["mean"], c["stats"][3]["mean"], c["stats"][5]["mean"]
                fh.write(f"  {b['seg_id']:20s}  "
                         f"{b2:+8.3f}% {c2:+8.3f}% {c2-b2:+7.3f}%  "
                         f"{b3:+8.3f}% {c3:+8.3f}% {c3-b3:+7.3f}%  "
                         f"{b5:+8.3f}% {c5:+8.3f}% {c5-b5:+7.3f}%\n")
            base_t2 = np.mean([s["stats"][2]["mean"] for s in base_active])
            comb_t2 = np.mean([s["stats"][2]["mean"] for s in comb_active])
            base_t3 = np.mean([s["stats"][3]["mean"] for s in base_active])
            comb_t3 = np.mean([s["stats"][3]["mean"] for s in comb_active])
            base_t5 = np.mean([s["stats"][5]["mean"] for s in base_active])
            comb_t5 = np.mean([s["stats"][5]["mean"] for s in comb_active])
            fh.write("  " + "-" * 110 + "\n")
            fh.write(f"  {'均值':20s}  "
                     f"{base_t2:+8.3f}% {comb_t2:+8.3f}% {comb_t2-base_t2:+7.3f}%  "
                     f"{base_t3:+8.3f}% {comb_t3:+8.3f}% {comb_t3-base_t3:+7.3f}%  "
                     f"{base_t5:+8.3f}% {comb_t5:+8.3f}% {comb_t5-base_t5:+7.3f}%\n")
            fh.write("\n")

            # 决策
            fh.write("六、生产决策\n")
            fh.write("-" * 80 + "\n")
            delta_t5 = comb_t5 - base_t5
            if delta_t5 > 0:
                fh.write(f"  v1.1 (含结构事件) OOS T+5 改善 +{delta_t5:.3f}%\n")
                fh.write(f"  决策: 采用 v1.1 作为生产物种 (range_species_v1.1)\n")
            else:
                fh.write(f"  v1.1 (含结构事件) OOS T+5 恶化 {delta_t5:.3f}%\n")
                fh.write(f"  决策: 保留 v1.0, 暂不采用 v1.1\n")
            fh.write("\n")

        fh.write("=" * 110 + "\n")
        fh.write(" 报告结束\n")
        fh.write("=" * 110 + "\n")

    print(f"\n报告已写入: {report_path}")


# ============== 主流程 ==============

def main():
    print("=" * 80)
    print("阶段52: 生产版震荡物种 v1.1 + 2022-2026 Replay")
    print("=" * 80)

    # 保存配置
    config_path = RANGE_DIR / "range_species_v11_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(SPECIES_CONFIG, f, ensure_ascii=False, indent=2)
    print(f"配置已写入: {config_path}")

    segs = load_segments()
    print(f"加载 {len(segs)} 段 (含 train+oos)")

    # 事件
    tech_event_names = load_screened_events()
    struct_event_names = load_screened_struct_events()
    combined_event_names = tech_event_names + struct_event_names
    print(f"技术事件: {len(tech_event_names)}, 结构事件: {len(struct_event_names)}, 合计: {len(combined_event_names)}")

    # IC 矩阵
    existing_ic_matrix = load_existing_ic_matrix()
    struct_ic_matrix = load_struct_ic_matrix()
    combined_ic_matrix = pl.concat([existing_ic_matrix, struct_ic_matrix], how="diagonal_relaxed")
    existing_ic_lookup = build_ic_lookup(existing_ic_matrix)
    combined_ic_lookup = build_ic_lookup(combined_ic_matrix)
    print(f"IC 矩阵: 技术事件 {len(existing_ic_matrix)} 行, 结构事件 {len(struct_ic_matrix)} 行")

    # Close
    close_matrix = load_close_matrix()
    close_with_idx, trading_dates, target_maps, close_lookups = build_close_lookup(close_matrix)
    print(f"Close 矩阵: {len(close_matrix):,} 行, {len(trading_dates)} 交易日")

    # 事件缓存
    existing_events_lookup = {}
    struct_events_lookup = {}
    for seg in segs:
        if seg["seg_id"] in REPLAY_SEG_IDS:
            existing_events_lookup[seg["seg_id"]] = load_events_for_segment(seg["seg_id"], seg["split"])
            struct_events_lookup[seg["seg_id"]] = load_struct_events_for_segment(seg["seg_id"], seg["split"])

    # 1. Baseline: 仅 100 技术事件 (v1.0)
    print(f"\n>>> [1/2] Baseline 回测 (v1.0, 100 技术事件)...")
    baseline_result = backtest_replay(
        segs, REPLAY_SEG_IDS, tech_event_names, existing_ic_lookup,
        close_with_idx, trading_dates, target_maps, close_lookups,
        existing_events_lookup, struct_events_lookup,
        use_struct=False, label="v1.0"
    )

    # 2. Combined: 100 + 18 结构事件 (v1.1)
    print(f"\n>>> [2/2] Combined 回测 (v1.1, 100+18 结构事件)...")
    combined_result = backtest_replay(
        segs, REPLAY_SEG_IDS, combined_event_names, combined_ic_lookup,
        close_with_idx, trading_dates, target_maps, close_lookups,
        existing_events_lookup, struct_events_lookup,
        use_struct=True, label="v1.1"
    )

    # 保存详细回测数据
    baseline_detail = pl.concat([
        s["topn_df"].with_columns([
            pl.lit(s["seg_id"]).alias("seg_id"),
            pl.lit("v1.0").alias("version"),
        ]) for s in baseline_result["segments"] if not s["topn_df"].is_empty()
    ], how="diagonal_relaxed") if any(not s["topn_df"].is_empty() for s in baseline_result["segments"]) else pl.DataFrame()
    if not baseline_detail.is_empty():
        baseline_detail.write_parquet(str(RANGE_DIR / "range_species_v11_baseline_replay.parquet"))
        print(f"Baseline 详细回测: {RANGE_DIR / 'range_species_v11_baseline_replay.parquet'}")

    combined_detail = pl.concat([
        s["topn_df"].with_columns([
            pl.lit(s["seg_id"]).alias("seg_id"),
            pl.lit("v1.1").alias("version"),
        ]) for s in combined_result["segments"] if not s["topn_df"].is_empty()
    ], how="diagonal_relaxed") if any(not s["topn_df"].is_empty() for s in combined_result["segments"]) else pl.DataFrame()
    if not combined_detail.is_empty():
        combined_detail.write_parquet(str(RANGE_DIR / "range_species_v11_combined_replay.parquet"))
        print(f"Combined 详细回测: {RANGE_DIR / 'range_species_v11_combined_replay.parquet'}")

    # 保存最新段 TOP-10 (range_202510) 作为生产输出
    latest_seg = next((s for s in combined_result["segments"] if s["seg_id"] == "range_202510"), None)
    if latest_seg and not latest_seg["topn_df"].is_empty():
        prod_path = RANGE_DIR / "range_species_v11_top10_range_202510.parquet"
        latest_seg["topn_df"].write_parquet(str(prod_path))
        print(f"生产 TOP-10 (range_202510): {prod_path}")

    # 写报告
    write_report(baseline_result, combined_result, REPLAY_SEG_IDS)

    # 决策汇总
    base_active = [s for s in baseline_result["segments"] if s["regime_active"]]
    comb_active = [s for s in combined_result["segments"] if s["regime_active"]]
    if base_active and comb_active:
        base_t5 = np.mean([s["stats"][5]["mean"] for s in base_active])
        comb_t5 = np.mean([s["stats"][5]["mean"] for s in comb_active])
        base_t2 = np.mean([s["stats"][2]["mean"] for s in base_active])
        comb_t2 = np.mean([s["stats"][2]["mean"] for s in comb_active])
        base_t3 = np.mean([s["stats"][3]["mean"] for s in base_active])
        comb_t3 = np.mean([s["stats"][3]["mean"] for s in comb_active])

        print(f"\n{'='*80}")
        print(f"2022-2026 Replay 汇总 (regime ON, {len(comb_active)} 段):")
        print(f"  v1.0 (100 技术事件): T+2={base_t2:+.3f}%  T+3={base_t3:+.3f}%  T+5={base_t5:+.3f}%")
        print(f"  v1.1 (100+18 结构):  T+2={comb_t2:+.3f}%  T+3={comb_t3:+.3f}%  T+5={comb_t5:+.3f}%")
        print(f"  Δ (v1.1 - v1.0):     T+2={comb_t2-base_t2:+.3f}%  T+3={comb_t3-base_t3:+.3f}%  T+5={comb_t5-base_t5:+.3f}%")
        print(f"{'='*80}")


if __name__ == "__main__":
    main()
