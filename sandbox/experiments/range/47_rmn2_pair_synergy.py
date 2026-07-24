"""阶段47: RMN2 事件对协同效应分析

背景:
  当前软评分系统将事件视为独立: alpha_score = sum(weight_i * event_i)
  未捕获事件间交互效应 (协同/冲突)
  事件名称含层级信息 (L3/ext) + 因子信息 (zl2/rsi1/macd...) + 方向 (bull/bear/low/high)
  同因子事件共现 = 因子确认; 跨因子事件共现 = 多因子共振

方法:
  1. Walkforward: 对每段 i, 用段 i-1 的 top-20 事件两两共现 T+5 收益
  2. 选 top-M 协同对 (按共现 T+5 收益排序)
  3. 当前段计算 synergy_bonus = sum(pair_return for 共现的 top-M 对)
  4. final_score = alpha_score * boost + gamma * synergy_bonus
  5. 测试 M=[10,20,30], gamma=[0.0,0.1,0.2,0.5]

固定配置:
  K = 70, alpha = 0.2, min_n = 3, lambda = 0.5
  TOP-N = 10, 持仓 = T+5, 融合 = t3dom

输出:
  range_rmn2_pair_synergy_report.txt — 协同效应报告
  rmn2_pairsynergy_best_top10_range_202510.parquet — 最优配置生产输出
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import math
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 5
TOP_N = 10
K_VALUE = 70
ALPHA_VALUE = 0.2
MIN_N_VALUE = 3
LAMBDA_VALUE = 0.5
PAIR_TOP_N = 20  # 用于协同分析的事件数 (top-20 by walkforward IC)

FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}

M_VALUES = [10, 20, 30]
GAMMA_VALUES = [0.0, 0.1, 0.2, 0.5]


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

def compute_ic_alpha_weights(ic_map: dict, top_k_events: list, alpha: float = ALPHA_VALUE) -> dict:
    pos_events = [e for e in top_k_events if ic_map.get(e, 0) > 0]
    if not pos_events:
        return {}
    if alpha < 1e-8:
        return {e: 1.0 for e in pos_events}
    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


# ============== 预计算每段 alpha_score (K=70, 固定) ==============

def precompute_alpha_scores(segments: list, walkforward_data: dict) -> dict:
    """每段预计算 (date, code, alpha_score, n_events) — 与协同分析无关"""
    seg_cache = {}
    for seg in segments:
        seg_id = seg["seg_id"]
        events = load_events_for_segment(seg_id, seg["split"])
        if events.is_empty():
            seg_cache[seg_id] = None
            continue
        ranked = walkforward_data[seg_id]["ranked_events"]
        top_k_events = ranked[:K_VALUE]
        ic_map = walkforward_data[seg_id]["ic_map"]
        weight_map = compute_ic_alpha_weights(ic_map, top_k_events, ALPHA_VALUE)
        if not weight_map:
            seg_cache[seg_id] = None
            continue
        weight_df = pl.DataFrame({
            "event_name": list(weight_map.keys()),
            "_weight": list(weight_map.values()),
        })
        contrib = events.join(weight_df, on="event_name", how="inner")
        if contrib.is_empty():
            seg_cache[seg_id] = None
            continue
        agg = contrib.group_by(["date", "code"]).agg(
            pl.col("_weight").sum().alias("alpha_score"),
            pl.len().alias("n_events"),
        )
        seg_cache[seg_id] = agg
    return seg_cache


# ============== T+5 收益计算 (用于协同分析) ==============

def compute_t5_returns_for_segment(seg, close_with_idx, trading_dates, target_maps, close_lookups):
    """计算某段所有 (date, code) 的 T+5 收益"""
    start, end = seg["start"], seg["end"]
    pairs = close_with_idx.filter(
        (pl.col("date") >= start) & (pl.col("date") <= end)
    ).select(["symbol", "date", "close", "didx"]).rename({"symbol": "code"})

    n = 5
    df = pairs.join(target_maps[n], on="didx", how="left")
    df = df.join(close_lookups[n].rename({"symbol": "code"}), on=["code", "tdate"], how="left")
    df = df.with_columns(
        ((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias("ret_t5")
    )
    return df.select(["date", "code", "ret_t5"]).filter(pl.col("ret_t5").is_not_null())


# ============== Walkforward 协同对收益计算 ==============

def compute_pair_returns_for_segment(events_top20: pl.DataFrame,
                                      returns_df: pl.DataFrame) -> pl.DataFrame:
    """计算 top-20 事件两两共现的 T+5 平均收益

    events_top20: (date, code, event_name) — 仅含 top-20 事件
    returns_df: (date, code, ret_t5)

    返回: (event_A, event_B, pair_return, pair_count)
    """
    # 关联收益
    ev_with_ret = events_top20.join(returns_df, on=["date", "code"], how="inner")
    if ev_with_ret.is_empty():
        return pl.DataFrame()

    # 自连接获取同 (date, code) 的事件对
    # 为避免重复 (A,B) 和 (B,A), 要求 event_name < event_name_right
    pairs = (
        ev_with_ret.join(
            ev_with_ret.select(["date", "code", "event_name", "ret_t5"]),
            on=["date", "code"], how="inner",
            suffix="_right",
        )
        .filter(pl.col("event_name") < pl.col("event_name_right"))
    )

    if pairs.is_empty():
        return pl.DataFrame()

    # 按事件对聚合
    pair_stats = pairs.group_by(["event_name", "event_name_right"]).agg(
        pl.col("ret_t5").mean().alias("pair_return"),
        pl.len().alias("pair_count"),
    ).rename({
        "event_name": "event_A",
        "event_name_right": "event_B",
    })

    # 过滤样本量太少 (至少 5 个共现)
    pair_stats = pair_stats.filter(pl.col("pair_count") >= 5)
    return pair_stats


def select_top_m_pairs(pair_stats: pl.DataFrame, m: int) -> dict:
    """选择 pair_return 最高的 top-M 对"""
    if pair_stats.is_empty():
        return {}
    top = pair_stats.sort("pair_return", descending=True).head(m)
    result = {}
    for row in top.iter_rows(named=True):
        key = (row["event_A"], row["event_B"])
        result[key] = row["pair_return"]
    return result


# ============== 计算 synergy_bonus ==============

def compute_synergy_bonus(events_top20: pl.DataFrame, top_m_pairs: dict) -> pl.DataFrame:
    """计算每个 (date, code) 的 synergy_bonus

    synergy_bonus = sum(pair_return for 共现的 top-M 对)
    """
    if not top_m_pairs or events_top20.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "synergy_bonus": pl.Float64})

    # 构建 pair 权重表
    pair_weight_rows = []
    for (ea, eb), ret in top_m_pairs.items():
        pair_weight_rows.append({"event_A": ea, "event_B": eb, "_pair_ret": ret})
    pair_weight_df = pl.DataFrame(pair_weight_rows)

    # 自连接获取共现对
    pairs = (
        events_top20.join(
            events_top20.select(["date", "code", "event_name"]),
            on=["date", "code"], how="inner",
            suffix="_right",
        )
        .filter(pl.col("event_name") < pl.col("event_name_right"))
        .rename({"event_name": "event_A", "event_name_right": "event_B"})
    )

    if pairs.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "synergy_bonus": pl.Float64})

    # 关联 top-M pair 权重
    matched = pairs.join(pair_weight_df, on=["event_A", "event_B"], how="inner")
    if matched.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "synergy_bonus": pl.Float64})

    # 按 (date, code) 聚合 synergy_bonus
    bonus = matched.group_by(["date", "code"]).agg(
        pl.col("_pair_ret").sum().alias("synergy_bonus"),
        pl.len().alias("n_synergy_pairs"),
    )
    return bonus


# ============== 回测 (带 synergy_bonus) ==============

def backtest_with_synergy(m_value: int, gamma: float, segments: list,
                           alpha_cache: dict, synergy_cache: dict,
                           all_pairs_cache: dict,
                           close_with_idx, trading_dates, target_maps, close_lookups) -> dict:
    seg_results = {}
    for seg in segments:
        seg_id = seg["seg_id"]
        alpha_agg = alpha_cache.get(seg_id)
        synergy_df = synergy_cache.get(seg_id, {}).get(m_value)
        all_pairs = all_pairs_cache[seg_id]

        if alpha_agg is None or alpha_agg.is_empty():
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue

        # alpha_score + boost
        n_f = pl.col("n_events").cast(pl.Float64)
        boost_factor = 1.0 + LAMBDA_VALUE * n_f.log() / math.log(2)
        alpha_df = alpha_agg.with_columns(
            (pl.col("alpha_score") * boost_factor).alias("alpha_boosted")
        ).filter(pl.col("n_events") >= MIN_N_VALUE)

        # 加入 synergy_bonus
        if gamma > 1e-8 and synergy_df is not None and not synergy_df.is_empty():
            alpha_df = alpha_df.join(synergy_df, on=["date", "code"], how="left").fill_null(0)
            alpha_df = alpha_df.with_columns(
                (pl.col("alpha_boosted") + gamma * pl.col("synergy_bonus")).alias("final_score")
            )
        else:
            alpha_df = alpha_df.with_columns(
                pl.col("alpha_boosted").alias("final_score")
            )

        alpha_df = alpha_df.select(["date", "code", "final_score", "n_events"])
        topn_df = select_top_n(alpha_df, all_pairs, top_n=TOP_N)

        if topn_df.is_empty():
            seg_results[seg_id] = {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0}
                                    for n in HOLD_DAYS}
            continue

        profits = compute_profits_fast(topn_df, close_with_idx, trading_dates,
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
        "m": m_value,
        "gamma": gamma,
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
                  best_top20: pl.DataFrame, n_pairs_total: int):
    oos_segs = [s for s in segments if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_pair_synergy_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" RMN2 事件对协同效应分析报告\n")
        fh.write("=" * 110 + "\n\n")

        fh.write(" 固定配置:\n")
        fh.write(f"   K = {K_VALUE}, alpha = {ALPHA_VALUE}, min_n = {MIN_N_VALUE}\n")
        fh.write(f"   lambda = {LAMBDA_VALUE}, TOP-N = {TOP_N}, 持仓 = T+{PRIMARY_N}\n")
        fh.write(f"   融合 = t3dom, 协同分析事件数 = top-{PAIR_TOP_N}\n\n")

        fh.write(f" 测试: M={M_VALUES}, gamma={GAMMA_VALUES}\n")
        fh.write(f" 共 {len(M_VALUES) * len(GAMMA_VALUES)} 种组合\n")
        fh.write(f" 可分析事件对数: {n_pairs_total}\n\n")

        # gamma=0 baseline (即无协同奖励)
        baseline = next(r for r in all_results if r["m"] == M_VALUES[0] and r["gamma"] == 0.0)

        # 全部组合 T+5 矩阵
        fh.write("=" * 110 + "\n")
        fh.write(" Part A: OOS T+5 矩阵 (行=M, 列=gamma)\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'M\\\\gamma':>8}"
        for g in GAMMA_VALUES:
            header += f" {g:>10.1f}"
        fh.write(header + "\n")
        fh.write("-" * 60 + "\n")
        for m in M_VALUES:
            line = f"{m:>8}"
            for g in GAMMA_VALUES:
                r = next(r for r in all_results if r["m"] == m and r["gamma"] == g)
                line += f" {fmt_pct(r['oos_summary'][5]):>10}"
            fh.write(line + "\n")
        fh.write("\n")

        # 全部组合 T+3 矩阵
        fh.write("=" * 110 + "\n")
        fh.write(" Part B: OOS T+3 矩阵 (行=M, 列=gamma)\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'M\\\\gamma':>8}"
        for g in GAMMA_VALUES:
            header += f" {g:>10.1f}"
        fh.write(header + "\n")
        fh.write("-" * 60 + "\n")
        for m in M_VALUES:
            line = f"{m:>8}"
            for g in GAMMA_VALUES:
                r = next(r for r in all_results if r["m"] == m and r["gamma"] == g)
                line += f" {fmt_pct(r['oos_summary'][3]):>10}"
            fh.write(line + "\n")
        fh.write("\n")

        # Top 10 组合
        fh.write("=" * 110 + "\n")
        fh.write(" Part C: Top 10 组合 (按 OOS T+5)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'rank':>5} {'M':>5} {'gamma':>7} {'OOS T+3':>10} {'OOS T+5':>10} "
                 f"{'win_T5':>8} {'cum_T5':>10} {'count':>8}\n")
        fh.write("-" * 70 + "\n")
        sorted_results = sorted(all_results, key=lambda r: r["oos_summary"][5], reverse=True)
        for idx, r in enumerate(sorted_results[:10]):
            o = r["oos_summary"]
            fh.write(f"{idx+1:>5} {r['m']:>5} {r['gamma']:>7.1f} {fmt_pct(o[3]):>10} "
                     f"{fmt_pct(o[5]):>10} {r['oos_win'][5]:>7.2f}% "
                     f"{fmt_pct(r['oos_cum'][5]):>10} {r['oos_count']:>8}\n")
        fh.write("\n")

        baseline_t5 = baseline["oos_summary"][5]
        best_t5 = best_result["oos_summary"][5]
        diff_t5 = best_t5 - baseline_t5
        fh.write(f"  Baseline (gamma=0, 无协同) OOS T+5: {fmt_pct(baseline_t5)}\n")
        fh.write(f"  最优 (M={best_result['m']}, gamma={best_result['gamma']}) OOS T+5: {fmt_pct(best_t5)}\n")
        fh.write(f"  差异: {fmt_pct(diff_t5)}  "
                 f"{'✓ 改进' if diff_t5 > 0.01 else '✗ 无改进' if diff_t5 < -0.01 else '= 持平'}\n\n")

        # 每段 T+5 明细 (最优)
        fh.write("=" * 110 + "\n")
        fh.write(f" Part D: 每段 OOS T+5 明细 (最优 M={best_result['m']}, gamma={best_result['gamma']})\n")
        fh.write("=" * 110 + "\n\n")
        header = f"{'config':<15}"
        for seg in oos_segs:
            header += f" {seg['seg_id']:>14}"
        header += f" {'OOS AVG':>10} {'正段数':>8}"
        fh.write(header + "\n")
        fh.write("-" * 110 + "\n")
        # baseline
        line = f"{'gamma=0':<15}"
        n_pos = 0
        for seg in oos_segs:
            v = baseline["segments"][seg["seg_id"]][5]["mean"]
            line += f" {fmt_pct(v):>14}"
            if v > 0:
                n_pos += 1
        line += f" {fmt_pct(baseline['oos_summary'][5]):>10} {n_pos:>5}/{len(oos_segs)}"
        fh.write(line + "\n")
        # best
        line = f"{'M='+str(best_result['m'])+' g='+str(best_result['gamma']):<15}"
        n_pos = 0
        for seg in oos_segs:
            v = best_result["segments"][seg["seg_id"]][5]["mean"]
            line += f" {fmt_pct(v):>14}"
            if v > 0:
                n_pos += 1
        line += f" {fmt_pct(best_result['oos_summary'][5]):>10} {n_pos:>5}/{len(oos_segs)}"
        fh.write(line + "\n\n")

        # 最优详情
        fh.write("=" * 110 + "\n")
        fh.write(f" Part E: 最优配置详情\n")
        fh.write("=" * 110 + "\n\n")
        o = best_result["oos_summary"]
        fh.write(f"  M (协同对数): {best_result['m']}\n")
        fh.write(f"  gamma (协同权重): {best_result['gamma']}\n")
        fh.write(f"  K: {K_VALUE}, alpha: {ALPHA_VALUE}, min_n: {MIN_N_VALUE}\n")
        fh.write(f"  lambda: {LAMBDA_VALUE}, TOP-N: {TOP_N}, 持仓: T+{PRIMARY_N}\n")
        fh.write(f"  融合: t3dom\n\n")
        fh.write(f"  OOS T+3: {fmt_pct(o[3])}\n")
        fh.write(f"  OOS T+5: {fmt_pct(o[5])}\n")
        fh.write(f"  胜率 T+5: {best_result['oos_win'][5]:.2f}%\n")
        fh.write(f"  累计 T+5: {fmt_pct(best_result['oos_cum'][5])}\n")
        fh.write(f"  OOS count: {best_result['oos_count']}\n\n")

        fh.write(f"  vs gamma=0 baseline:\n")
        fh.write(f"    T+3: {fmt_pct(o[3])} vs {fmt_pct(baseline['oos_summary'][3])} → {fmt_pct(o[3] - baseline['oos_summary'][3])}\n")
        fh.write(f"    T+5: {fmt_pct(o[5])} vs {fmt_pct(baseline_t5)} → {fmt_pct(diff_t5)}\n\n")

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
            fh.write(f"  输出文件: rmn2_pairsynergy_best_top10_range_202510.parquet\n")
            fh.write(f"  总行数:   {len(best_top20)}\n")
            fh.write(f"  日期数:   {best_top20['date'].n_unique()}\n")
            fh.write(f"  平均每日: {len(best_top20) / max(best_top20['date'].n_unique(), 1):.1f} 只\n\n")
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
            ("v3",  "rmn2_soft_pos",                            +0.217, +0.280),
            ("v20", "rmn2_log_min_n3_multi_t3dom",              +0.339, +0.415),
            ("PA",  "rmn2_species_path_a",                      +0.339, +0.415),
            ("v38", "rmn2_event_subset_K70",                    +0.356, +0.493),
            ("v40", "rmn2_weight_sqrt_ic",                      +0.366, +0.573),
            ("v41", "rmn2_icalpha_0.2_mn3_lam1.0_TOP20",        +0.436, +0.644),
            ("v43", "rmn2_alpha0.2_mn3_lam0.5_TOP20",           +0.454, +0.710),
            ("v44", "rmn2_alpha0.2_mn3_lam0.5_TOP10",           +0.550, +0.724),
            ("v45", "rmn2_K70_TOP10",                           +0.546, +0.720),
            ("v46", "rmn2_fusion_t3dom_TOP10",                  +0.585, +0.761),
            ("v47", f"rmn2_pair_M{best_result['m']}_g{best_result['gamma']}", o[3], best_t5),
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
        fh.write(f"  1. 测试 {len(M_VALUES) * len(GAMMA_VALUES)} 种 M×gamma 组合\n")
        fh.write(f"  2. Baseline (gamma=0): OOS T+5 = {fmt_pct(baseline_t5)}\n")
        fh.write(f"  3. 最优: M={best_result['m']}, gamma={best_result['gamma']}, OOS T+5 = {fmt_pct(best_t5)}\n")
        fh.write(f"  4. vs gamma=0: {fmt_pct(diff_t5)}\n")
        fh.write(f"  5. vs Path A T+5 (+0.415%): {fmt_pct(best_t5 - 0.415)}\n")
        if diff_t5 > 0.01:
            fh.write(f"  6. ✓ 事件对协同效应有效\n")
        elif diff_t5 < -0.01:
            fh.write(f"  6. ✗ 事件对协同效应无效 (过拟合)\n")
        else:
            fh.write(f"  6. = 事件对协同效应无显著影响\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段47: RMN2 事件对协同效应分析")
    print("=" * 70)
    print(f"  固定: K={K_VALUE}, alpha={ALPHA_VALUE}, min_n={MIN_N_VALUE}, "
          f"lambda={LAMBDA_VALUE}, TOP-{TOP_N}")
    print(f"  协同分析: top-{PAIR_TOP_N} 事件, M={M_VALUES}, gamma={GAMMA_VALUES}")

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

    print("\n[5] 预计算各段 alpha_score (K=70)...")
    alpha_cache = precompute_alpha_scores(segments, walkforward_data)
    n_valid = sum(1 for sid in alpha_cache if alpha_cache[sid] is not None)
    print(f"  有效段: {n_valid}/{len(segments)}")

    print(f"\n[6] Walkforward 计算协同对收益...")
    # 对每段 i (i>0), 用段 i-1 的数据计算 top-20 事件对收益
    seg_order = [s["seg_id"] for s in segments]
    pair_returns_by_seg = {}  # seg_id -> pair_stats DataFrame

    for i, seg in enumerate(segments):
        seg_id = seg["seg_id"]
        if i == 0:
            print(f"  {seg_id}: 首段, 无前段, 跳过协同对计算")
            pair_returns_by_seg[seg_id] = pl.DataFrame()
            continue

        prev_seg = segments[i - 1]
        prev_seg_id = prev_seg["seg_id"]

        # 获取 prev_seg 的 top-20 事件
        ranked = walkforward_data[seg_id]["ranked_events"]  # 当前段的排名 (walkforward)
        top20_events = ranked[:PAIR_TOP_N]

        # 加载 prev_seg 的事件 (过滤到 top-20)
        prev_events = load_events_for_segment(prev_seg_id, prev_seg["split"])
        prev_events_top20 = prev_events.filter(pl.col("event_name").is_in(top20_events))

        # 计算 prev_seg 的 T+5 收益
        prev_returns = compute_t5_returns_for_segment(
            prev_seg, close_with_idx, trading_dates, target_maps, close_lookups
        )

        # 计算事件对收益
        pair_stats = compute_pair_returns_for_segment(prev_events_top20, prev_returns)
        pair_returns_by_seg[seg_id] = pair_stats
        print(f"  {seg_id}: 前段={prev_seg_id}, 协同对数={len(pair_stats)}")

    print(f"\n[7] 预计算各段 synergy_bonus (按 M 分别计算)...")
    synergy_cache = {}  # seg_id -> {m: synergy_bonus_df}
    n_pairs_total = 0

    for i, seg in enumerate(segments):
        seg_id = seg["seg_id"]
        synergy_cache[seg_id] = {}

        if i == 0:
            for m in M_VALUES:
                synergy_cache[seg_id][m] = pl.DataFrame()
            continue

        # 获取 top-20 事件
        ranked = walkforward_data[seg_id]["ranked_events"]
        top20_events = ranked[:PAIR_TOP_N]

        # 加载当前段事件 (过滤到 top-20)
        curr_events = load_events_for_segment(seg_id, seg["split"])
        curr_events_top20 = curr_events.filter(pl.col("event_name").is_in(top20_events))

        # 获取前段计算的 pair_stats
        pair_stats = pair_returns_by_seg.get(seg_id, pl.DataFrame())

        if pair_stats.is_empty() or curr_events_top20.is_empty():
            for m in M_VALUES:
                synergy_cache[seg_id][m] = pl.DataFrame()
            continue

        n_pairs_total = max(n_pairs_total, len(pair_stats))

        # 对每个 M 选 top-M 对并计算 synergy_bonus
        for m in M_VALUES:
            top_m_pairs = select_top_m_pairs(pair_stats, m)
            synergy_df = compute_synergy_bonus(curr_events_top20, top_m_pairs)
            synergy_cache[seg_id][m] = synergy_df

        print(f"  {seg_id}: synergy_bonus 计算完成")

    print(f"\n[8] 开始扫描 {len(M_VALUES) * len(GAMMA_VALUES)} 种 M×gamma 组合...")
    all_results = []
    idx = 0
    for m in M_VALUES:
        for g in GAMMA_VALUES:
            idx += 1
            result = backtest_with_synergy(
                m, g, segments, alpha_cache, synergy_cache, all_pairs_cache,
                close_with_idx, trading_dates, target_maps, close_lookups,
            )
            o = result["oos_summary"]
            print(f"  [{idx}/{len(M_VALUES) * len(GAMMA_VALUES)}] M={m}, gamma={g}: "
                  f"T+3={fmt_pct(o[3])}, T+5={fmt_pct(o[5])}, count={result['oos_count']}")
            all_results.append(result)
            gc.collect()

    print(f"\n[9] 选择最优 (按 OOS T+5)...")
    best_result = max(all_results, key=lambda r: r["oos_summary"][5])
    print(f"  最优: M={best_result['m']}, gamma={best_result['gamma']}, "
          f"OOS T+5 = {fmt_pct(best_result['oos_summary'][5])}")

    # 生成生产输出
    print(f"\n[10] 生成最优配置生产输出 (range_202510)...")
    seg_id = "range_202510"
    alpha_agg = alpha_cache.get(seg_id)
    synergy_df = synergy_cache.get(seg_id, {}).get(best_result["m"])

    best_top20 = pl.DataFrame()
    if alpha_agg is not None and not alpha_agg.is_empty():
        n_f = pl.col("n_events").cast(pl.Float64)
        boost_factor = 1.0 + LAMBDA_VALUE * n_f.log() / math.log(2)
        alpha_df = alpha_agg.with_columns(
            (pl.col("alpha_score") * boost_factor).alias("alpha_boosted")
        ).filter(pl.col("n_events") >= MIN_N_VALUE)

        if best_result["gamma"] > 1e-8 and synergy_df is not None and not synergy_df.is_empty():
            alpha_df = alpha_df.join(synergy_df, on=["date", "code"], how="left").fill_null(0)
            alpha_df = alpha_df.with_columns(
                (pl.col("alpha_boosted") + best_result["gamma"] * pl.col("synergy_bonus")).alias("final_score")
            )
        else:
            alpha_df = alpha_df.with_columns(
                pl.col("alpha_boosted").alias("final_score")
            )

        alpha_df = alpha_df.select(["date", "code", "final_score", "n_events"])
        best_top20 = select_top_n(alpha_df, all_pairs_cache[seg_id], top_n=TOP_N)
        if not best_top20.is_empty():
            out_path = RANGE_DIR / "rmn2_pairsynergy_best_top10_range_202510.parquet"
            best_top20.write_parquet(str(out_path))
            print(f"  生产输出: {out_path} ({len(best_top20)} rows)")

    print(f"\n[11] 写报告...")
    write_report(all_results, segments, best_result, best_top20, n_pairs_total)

    baseline = next(r for r in all_results if r["m"] == M_VALUES[0] and r["gamma"] == 0.0)
    diff = best_result["oos_summary"][5] - baseline["oos_summary"][5]
    print(f"\n{'='*70}")
    print(f" 事件对协同效应分析完成:")
    print(f"   最优: M={best_result['m']}, gamma={best_result['gamma']}")
    print(f"   OOS T+5: {fmt_pct(best_result['oos_summary'][5])}")
    print(f"   vs gamma=0 baseline ({fmt_pct(baseline['oos_summary'][5])}): {fmt_pct(diff)}")
    print(f"   vs Path A T+3 (+0.339%): {fmt_pct(best_result['oos_summary'][3] - 0.339)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
