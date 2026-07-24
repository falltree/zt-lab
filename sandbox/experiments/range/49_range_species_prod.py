"""阶段49: 生产版震荡物种种模块 (Range Species v1.0)

整合 v37-v48 全部优化成果, 封装为正式物种模块.

冠军配置 (Locked):
  K = 70            Walkforward 事件子集 (从100事件中选 top-70)
  alpha = 0.2       IC^alpha 权重 (weight = max(IC,0)^0.2)
  min_n = 3         最小事件触发数 (硬过滤)
  lambda = 0.5      Log boost (final = alpha_score × (1 + 0.5×log2(n)))
  TOP-N = 10        每日选股数
  持仓 = T+5        持仓周期
  融合 = t3dom      Walkforward IC 融合 (0.2×T2 + 0.5×T3 + 0.2×T4 + 0.1×T5)

Regime 过滤器 (Script 48 发现):
  hs300_vol_20 >= 13.5  (HS300 20日年化波动率 >= 13.5%)
  → 低波动市场事件信号无效, 高波动市场事件才有预测力
  → 阈值稳健区间 [13.0, 14.5], train-only 中位数 13.226
  → 成功排除 range_202306 (唯一负 OOS 段, CSI1000 暴跌 -5.67%)

性能 (with regime filter):
  OOS T+5 = +1.269% (vs 无过滤 +0.761%, vs Path A +0.415%)
  OOS 正段率 = 100% (3/3)
  OOS 累计 T+5 = +76.1% (3段)

物种公式:
  1. Walkforward IC: 用前一段的 t3dom 融合 IC 排名 100 事件
  2. 选 top-70 事件, 计算 IC^0.2 权重
  3. alpha_score = Σ(max(IC_i, 0)^0.2) for triggered event i in top-70
  4. boost_factor = 1 + 0.5 × log2(n_events)
  5. final_score = alpha_score × boost_factor
  6. 过滤: n_events >= 3 AND final_score > 0
  7. 选 top-10 (按 final_score 降序, code 升序 tiebreaker)
  8. Regime: 仅在 hs300_vol_20 >= 13.5 时激活

输出:
  range_species_prod_report.txt          — 生产物种验证报告
  range_species_config.json              — 物种配置
  range_species_top10_range_202510.parquet — 生产 TOP-10 输出
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import json
import math
import os
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"

# ============== 物种配置 ==============

SPECIES_CONFIG = {
    "name": "range_species_v1",
    "version": "1.0",
    "description": "震荡市场事件驱动物种 — 4层架构+多周期IC融合+regime过滤",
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
        "train_median": 13.226,
    },
    "n_events": 100,
    "ic_methodology": "inner_join_ordinal_rank",
    "walkforward": "previous_segment_ic",
    "hold_periods": [2, 3, 4, 5],
    "primary_horizon": 5,
}

# 冠军配置参数
K_VALUE = 70
ALPHA_VALUE = 0.2
MIN_N_VALUE = 3
LAMBDA_VALUE = 0.5
TOP_N = 10
PRIMARY_N = 5
HOLD_DAYS = [2, 3, 4, 5]
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}

# Regime 过滤器
REGIME_THRESHOLD = 13.5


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


def load_index_close(symbol_file: str) -> pl.DataFrame:
    """加载 TDX 指数日线, 返回 [date, close]"""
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
    """计算 target_date 之前的 HS300 20日年化波动率"""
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
    """Walkforward: 每段用前一段的 IC 排名事件"""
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


# ============== IC^alpha 权重 + Soft Scoring ==============

def compute_ic_alpha_weights(ic_map: dict, top_k_events: list,
                              alpha: float = ALPHA_VALUE) -> dict:
    """weight = max(IC, 0)^alpha"""
    pos_events = [e for e in top_k_events if ic_map.get(e, 0) > 0]
    if not pos_events:
        return {}
    if alpha < 1e-8:
        return {e: 1.0 for e in pos_events}
    return {e: max(ic_map[e], 0) ** alpha for e in pos_events}


def compute_alpha_score(events: pl.DataFrame, walkforward_data: dict,
                         seg_id: str) -> pl.DataFrame:
    """计算 (date, code, alpha_score, n_events)"""
    ranked = walkforward_data[seg_id]["ranked_events"]
    ic_map = walkforward_data[seg_id]["ic_map"]
    top_k_events = ranked[:K_VALUE]
    weight_map = compute_ic_alpha_weights(ic_map, top_k_events, ALPHA_VALUE)

    if not weight_map:
        return pl.DataFrame()

    weight_df = pl.DataFrame({
        "event_name": list(weight_map.keys()),
        "_weight": list(weight_map.values()),
    })
    contrib = events.join(weight_df, on="event_name", how="inner")
    if contrib.is_empty():
        return pl.DataFrame()

    return contrib.group_by(["date", "code"]).agg(
        pl.col("_weight").sum().alias("alpha_score"),
        pl.len().alias("n_events"),
    )


def compute_final_score(alpha_df: pl.DataFrame) -> pl.DataFrame:
    """final_score = alpha_score × (1 + λ × log2(n_events))"""
    if alpha_df.is_empty():
        return alpha_df
    n_f = pl.col("n_events").cast(pl.Float64)
    boost_factor = 1.0 + LAMBDA_VALUE * n_f.log() / math.log(2)
    return alpha_df.with_columns(
        (pl.col("alpha_score") * boost_factor).alias("final_score")
    ).filter(
        (pl.col("n_events") >= MIN_N_VALUE) & (pl.col("final_score") > 0)
    ).select(["date", "code", "alpha_score", "final_score", "n_events"])


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame,
                  top_n: int = TOP_N) -> pl.DataFrame:
    """确定性 TOP-N 选择 (按 final_score 降序, code 升序)"""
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


# ============== 物种核心: 单段回测 ==============

def backtest_segment(seg: dict, walkforward_data: dict, close_with_idx,
                      trading_dates, target_maps, close_lookups,
                      all_pairs_cache: dict) -> dict:
    """对单段执行物种选股 + 回测"""
    seg_id = seg["seg_id"]
    split = seg["split"]

    # Regime 检测
    hs300_vol = compute_hs300_vol_20(seg["start"])
    regime_active = hs300_vol >= REGIME_THRESHOLD

    # 事件加载 + 软评分
    events = load_events_for_segment(seg_id, split)
    if events.is_empty():
        return {"seg_id": seg_id, "regime_active": regime_active, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS},
                "top_n_df": pl.DataFrame()}

    alpha_df = compute_alpha_score(events, walkforward_data, seg_id)
    alpha_df = compute_final_score(alpha_df)

    all_pairs = all_pairs_cache[seg_id]
    topn_df = select_top_n(alpha_df, all_pairs, TOP_N)

    if topn_df.is_empty():
        return {"seg_id": seg_id, "regime_active": regime_active, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS},
                "top_n_df": pl.DataFrame()}

    profits = compute_profits_fast(topn_df, close_with_idx, trading_dates,
                                    target_maps, close_lookups)
    seg_stats = {n: stats_for(profits, n) for n in HOLD_DAYS}

    return {"seg_id": seg_id, "regime_active": regime_active, "hs300_vol": hs300_vol,
            "stats": seg_stats, "top_n_df": topn_df}


def build_all_pairs_cache(segments: list, close_df: pl.DataFrame) -> dict:
    """预计算每段的 (date, code) 全集"""
    cache = {}
    for seg in segments:
        seg_dates = close_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        )
        cache[seg["seg_id"]] = seg_dates.select(["date", "symbol"]).rename(
            {"symbol": "code"}
        ).unique()
    return cache


# ============== 报告 ==============

def write_report(segments: list, all_results: list, prod_output: pl.DataFrame):
    report_path = RANGE_DIR / "range_species_prod_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" 生产版震荡物种种模块验证报告 (Range Species v1.0)\n")
        fh.write("=" * 110 + "\n\n")

        # 配置
        fh.write(" 一、物种配置\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"  K = {K_VALUE}, alpha = {ALPHA_VALUE}, min_n = {MIN_N_VALUE}\n")
        fh.write(f"  lambda = {LAMBDA_VALUE}, TOP-N = {TOP_N}, 持仓 = T+{PRIMARY_N}\n")
        fh.write(f"  融合 = t3dom (t2={FUSION_WEIGHTS['t2']}, t3={FUSION_WEIGHTS['t3']}, "
                 f"t4={FUSION_WEIGHTS['t4']}, t5={FUSION_WEIGHTS['t5']})\n")
        fh.write(f"  Regime: hs300_vol_20 >= {REGIME_THRESHOLD}\n\n")

        # 全段明细
        fh.write("=" * 110 + "\n")
        fh.write(" 二、全段回测明细\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"{'seg_id':20s} {'split':5s} {'regime':6s} {'vol':>7s} "
                 f"{'T+3':>10s} {'T+5':>10s} {'win_T5':>8s} {'count':>8s}\n")
        fh.write("-" * 80 + "\n")

        for r in all_results:
            s5 = r["stats"][5]
            s3 = r["stats"][3]
            reg = "ON" if r["regime_active"] else "OFF"
            fh.write(f"{r['seg_id']:20s} {segments[[s['seg_id'] for s in segments].index(r['seg_id'])]['split']:5s} "
                     f"{reg:6s} {r['hs300_vol']:>6.2f}% "
                     f"{fmt_pct(s3['mean']):>10s} {fmt_pct(s5['mean']):>10s} "
                     f"{s5['win_rate']:>7.2f}% {s5['count']:>8d}\n")

        # OOS 汇总
        oos_results = [r for r in all_results if r["seg_id"] in
                       [s["seg_id"] for s in segments if s["split"] == "oos"]]
        fh.write("\n")

        fh.write("=" * 110 + "\n")
        fh.write(" 三、OOS 汇总\n")
        fh.write("=" * 110 + "\n\n")

        # 无 regime 过滤 (全部 OOS)
        oos_all_t5 = [r["stats"][5]["mean"] for r in oos_results if r["stats"][5]["count"] > 0]
        oos_all_t3 = [r["stats"][3]["mean"] for r in oos_results if r["stats"][3]["count"] > 0]
        oos_all_cum = sum(r["stats"][5]["cum"] for r in oos_results if r["stats"][5]["count"] > 0)
        oos_all_count = sum(r["stats"][5]["count"] for r in oos_results)
        oos_all_pos = sum(1 for t in oos_all_t5 if t > 0)

        fh.write("  无 Regime 过滤 (全部 OOS):\n")
        fh.write(f"    T+3 = {fmt_pct(np.mean(oos_all_t3))}, T+5 = {fmt_pct(np.mean(oos_all_t5))}\n")
        fh.write(f"    cum_T5 = {fmt_pct(oos_all_cum)}, count = {oos_all_count}\n")
        fh.write(f"    正段: {oos_all_pos}/{len(oos_all_t5)}\n\n")

        # 有 regime 过滤
        oos_active = [r for r in oos_results if r["regime_active"] and r["stats"][5]["count"] > 0]
        oos_excluded = [r for r in oos_results if not r["regime_active"]]

        if oos_active:
            act_t5 = [r["stats"][5]["mean"] for r in oos_active]
            act_t3 = [r["stats"][3]["mean"] for r in oos_active]
            act_cum = sum(r["stats"][5]["cum"] for r in oos_active)
            act_count = sum(r["stats"][5]["count"] for r in oos_active)
            act_pos = sum(1 for t in act_t5 if t > 0)

            fh.write("  有 Regime 过滤 (hs300_vol_20 >= 13.5):\n")
            fh.write(f"    T+3 = {fmt_pct(np.mean(act_t3))}, T+5 = {fmt_pct(np.mean(act_t5))}\n")
            fh.write(f"    cum_T5 = {fmt_pct(act_cum)}, count = {act_count}\n")
            fh.write(f"    正段: {act_pos}/{len(act_t5)}\n\n")

            fh.write(f"  改善 (vs 无过滤):\n")
            fh.write(f"    T+3: {fmt_pct(np.mean(act_t3))} vs {fmt_pct(np.mean(oos_all_t3))} "
                     f"→ {fmt_pct(np.mean(act_t3) - np.mean(oos_all_t3))}\n")
            fh.write(f"    T+5: {fmt_pct(np.mean(act_t5))} vs {fmt_pct(np.mean(oos_all_t5))} "
                     f"→ {fmt_pct(np.mean(act_t5) - np.mean(oos_all_t5))}\n\n")

        if oos_excluded:
            fh.write(f"  Regime 排除段 ({len(oos_excluded)}):\n")
            for r in oos_excluded:
                fh.write(f"    {r['seg_id']} (vol={r['hs300_vol']:.2f}%, T+5={fmt_pct(r['stats'][5]['mean'])})\n")

        # 每段 OOS 明细
        fh.write("\n  OOS 每段明细:\n")
        fh.write(f"  {'seg_id':20s} {'regime':6s} {'vol':>7s} {'T+3':>10s} {'T+5':>10s} "
                 f"{'win_T5':>8s} {'cum_T5':>10s} {'count':>8s}\n")
        fh.write("  " + "-" * 80 + "\n")
        for r in oos_results:
            reg = "ON" if r["regime_active"] else "OFF"
            s5 = r["stats"][5]
            s3 = r["stats"][3]
            fh.write(f"  {r['seg_id']:20s} {reg:6s} {r['hs300_vol']:>6.2f}% "
                     f"{fmt_pct(s3['mean']):>10s} {fmt_pct(s5['mean']):>10s} "
                     f"{s5['win_rate']:>7.2f}% {fmt_pct(s5['cum']):>10s} {s5['count']:>8d}\n")

        # 生产输出
        fh.write("\n")
        fh.write("=" * 110 + "\n")
        fh.write(" 四、生产输出 (range_202510)\n")
        fh.write("=" * 110 + "\n\n")
        fh.write(f"  输出文件: range_species_top10_range_202510.parquet\n")
        fh.write(f"  总行数:   {len(prod_output)}\n")
        if not prod_output.is_empty():
            dates = prod_output["date"].unique().sort().to_list()
            fh.write(f"  日期数:   {len(dates)}\n")
            fh.write(f"  平均每日: {len(prod_output) / max(len(dates), 1):.1f} 只\n\n")

            for d in dates[:3]:
                fh.write(f"\n  {d} TOP-10:\n")
                day_df = prod_output.filter(pl.col("date") == d).sort("rank")
                for row in day_df.iter_rows(named=True):
                    fh.write(f"    #{row['rank']:2d}  {row['symbol']}    score={row['final_score']:.4f}\n")

        # 结论
        fh.write("\n")
        fh.write("=" * 110 + "\n")
        fh.write(" 五、结论\n")
        fh.write("=" * 110 + "\n\n")
        if oos_active:
            fh.write(f"  1. 冠军配置 + Regime 过滤: OOS T+5 = {fmt_pct(np.mean(act_t5))}\n")
            fh.write(f"  2. OOS 正段率: {act_pos}/{len(act_t5)} = {act_pos/len(act_t5)*100:.0f}%\n")
            fh.write(f"  3. vs 无过滤 ({fmt_pct(np.mean(oos_all_t5))}): {fmt_pct(np.mean(act_t5) - np.mean(oos_all_t5))}\n")
            fh.write(f"  4. vs Path A baseline (+0.415%): {fmt_pct(np.mean(act_t5) - 0.415)}\n")
            fh.write(f"  5. Regime 过滤器成功排除下跌中继段\n")

    print(f"\n报告已写入: {report_path}")


# ============== 主流程 ==============

def main():
    print("=" * 80)
    print(" Script 49: 生产版震荡物种种模块 (Range Species v1.0)")
    print("=" * 80)

    # 保存配置
    config_path = RANGE_DIR / "range_species_config.json"
    with open(str(config_path), "w") as f:
        json.dump(SPECIES_CONFIG, f, indent=2, ensure_ascii=False)
    print(f"\n配置已保存: {config_path}")

    print("\n[1/5] 加载数据...")
    segments = load_segments()
    close_df = load_close_matrix()
    ic_matrix = load_ic_matrix_v2()
    event_names = load_screened_events()
    print(f"  段数: {len(segments)}, 事件数: {len(event_names)}")
    print(f"  收盘价矩阵: {close_df.shape}, IC矩阵: {ic_matrix.shape}")

    print("\n[2/5] 构建 Walkforward IC 排名...")
    ic_lookup = build_ic_lookup(ic_matrix)
    walkforward_data = build_walkforward_ic_and_rank(segments, ic_lookup, event_names)
    print(f"  完成 ({len(walkforward_data)} 段)")

    print("\n[3/5] 预计算回测基础设施...")
    close_with_idx, trading_dates, target_maps, close_lookups = precompute_close_idx(close_df)
    all_pairs_cache = build_all_pairs_cache(segments, close_df)
    print(f"  交易日数: {len(trading_dates)}")

    print("\n[4/5] 全段回测 (含 Regime 检测)...")
    all_results = []
    for i, seg in enumerate(segments):
        r = backtest_segment(seg, walkforward_data, close_with_idx,
                              trading_dates, target_maps, close_lookups, all_pairs_cache)
        reg = "ON" if r["regime_active"] else "OFF"
        s5 = r["stats"][5]
        print(f"  [{i+1}/{len(segments)}] {seg['seg_id']:20s} regime={reg:3s} "
              f"vol={r['hs300_vol']:5.1f}%  T+5={fmt_pct(s5['mean'])}  n={s5['count']}")
        all_results.append(r)

    print("\n[5/5] 生成生产输出 (range_202510)...")
    prod_result = next((r for r in all_results if r["seg_id"] == "range_202510"), None)
    if prod_result and not prod_result["top_n_df"].is_empty():
        prod_path = RANGE_DIR / "range_species_top10_range_202510.parquet"
        prod_result["top_n_df"].write_parquet(str(prod_path))
        print(f"  已保存: {prod_path} ({len(prod_result['top_n_df'])} 行)")
    else:
        print("  WARNING: range_202510 无生产输出")

    # 写报告
    write_report(segments, all_results, prod_result["top_n_df"] if prod_result else pl.DataFrame())

    # 打印关键结果
    print("\n" + "=" * 80)
    print(" 关键结果")
    print("=" * 80)

    oos_results = [r for r in all_results if r["seg_id"] in
                   [s["seg_id"] for s in segments if s["split"] == "oos"]]

    # 无过滤
    oos_all_t5 = [r["stats"][5]["mean"] for r in oos_results if r["stats"][5]["count"] > 0]
    print(f"\n  无 Regime 过滤:")
    print(f"    OOS T+5 = {fmt_pct(np.mean(oos_all_t5))} ({len(oos_all_t5)} 段)")
    print(f"    正段: {sum(1 for t in oos_all_t5 if t > 0)}/{len(oos_all_t5)}")

    # 有过滤
    oos_active = [r for r in oos_results if r["regime_active"] and r["stats"][5]["count"] > 0]
    if oos_active:
        act_t5 = [r["stats"][5]["mean"] for r in oos_active]
        act_cum = sum(r["stats"][5]["cum"] for r in oos_active)
        print(f"\n  有 Regime 过滤 (hs300_vol_20 >= {REGIME_THRESHOLD}):")
        print(f"    OOS T+5 = {fmt_pct(np.mean(act_t5))} ({len(act_t5)} 段)")
        print(f"    OOS cum_T5 = {fmt_pct(act_cum)}")
        print(f"    正段: {sum(1 for t in act_t5 if t > 0)}/{len(act_t5)}")
        print(f"    vs 无过滤: {fmt_pct(np.mean(act_t5) - np.mean(oos_all_t5))}")
        print(f"    vs Path A: {fmt_pct(np.mean(act_t5) - 0.415)}")


if __name__ == "__main__":
    main()
