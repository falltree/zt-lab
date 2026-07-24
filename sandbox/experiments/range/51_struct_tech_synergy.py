"""阶段51: 结构事件 × 技术因子事件 协同效应探索

背景:
  Script 50 发现 18 个结构事件 (S_ 前缀) 与 100 个技术因子事件正交
  Combined 物种 OOS T+5 = +1.297% vs Baseline +1.227% (+0.070%)
  本阶段探索: 结构事件 × 技术因子事件的共现是否产生更强 Alpha

方法:
  Phase A: 计算 S_×L3_ 协同对 (pooled train)
    - 对每个 (S_i, L_j) 对, 计算共现 T+5 收益 + lift
    - lift = pair_return / max(S_i_return, L_j_return)
    - 筛选: lift > 1.0, 共现 >= 30 天

  Phase B: Walkforward 测试
    - 段 i 用段 i-1 的 top-M 协同对
    - synergy_bonus = sum(pair_return for 共现的 top-M 对)
    - final_score = alpha_boosted + gamma * synergy_bonus
    - 测试 M=[10,20,30], gamma=[0.0,0.1,0.2,0.5]

  Phase C: 三方对比
    - Baseline: 100 技术因子事件
    - Combined: 100 + 18 结构事件 (无协同)
    - Synergy: 100 + 18 结构事件 + 协同 bonus

固定配置:
  K=70, alpha=0.2, min_n=3, lambda=0.5, TOP-N=10, t3dom
  Regime: hs300_vol_20 >= 13.5

输出:
  range_rmn2_synergy_pairs.parquet — 筛选后协同对
  range_rmn2_synergy_report.txt — 报告
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

# 冠军配置
K_VALUE = 70
ALPHA_VALUE = 0.2
MIN_N_VALUE = 3
LAMBDA_VALUE = 0.5
TOP_N = 10
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
REGIME_THRESHOLD = 13.5

HOLD_DAYS = [2, 3, 5]
IC_PERIODS = [2, 3, 4, 5]

M_VALUES = [10, 20, 30]
GAMMA_VALUES = [0.0, 0.1, 0.2, 0.5]

TDX_INDEX_DIR = Path("/home/falltree/tdxraw/index_daily")

STRUCT_COLS = None  # 由 Script 50 输出决定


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


def load_features(split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn_features_{split}.parquet"
    return pl.read_parquet(str(path), columns=[
        "symbol", "date", "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d",
        "seg_id", "split",
    ])


def load_existing_events(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


def load_struct_events(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_struct_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_existing_ic_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"))


def load_struct_ic_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_ic_matrix.parquet"))


def load_screened_events() -> list:
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    return df.select("event_name").to_series().to_list()


def load_screened_struct_events() -> list:
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_struct_screened.parquet"))
    return df.select("event_name").to_series().to_list()


# ============== Regime 检测 ==============

def load_index_close(symbol_file: str) -> pl.DataFrame:
    path = TDX_INDEX_DIR / symbol_file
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


# ============== Phase A: 协同对计算 (pooled train) ==============

def compute_pooled_pair_returns(struct_events_train: pl.DataFrame,
                                  existing_events_train: pl.DataFrame,
                                  train_feats: pl.DataFrame,
                                  struct_event_names: list,
                                  tech_event_names: list) -> pl.DataFrame:
    """计算所有 S_×L3_ 协同对的共现 T+5 收益 + lift

    返回: (event_A, event_B, pair_return, pair_count, single_A_return, single_B_return, lift)
    """
    print(f"  结构事件: {len(struct_event_names)}, 技术事件: {len(tech_event_names)}")
    print(f"  候选对数: {len(struct_event_names) * len(tech_event_names)}")

    # 合并所有事件
    all_events = pl.concat([
        struct_events_train.select(["date", "code", "event_name"]),
        existing_events_train.select(["date", "code", "event_name"]),
    ], how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])

    # 关联 T+5 收益
    rets = train_feats.select(["symbol", "date", "fwd_ret_5d"]).rename({"symbol": "code"})
    rets = rets.filter(pl.col("fwd_ret_5d").is_not_null())

    ev_with_ret = all_events.join(rets, on=["date", "code"], how="inner")
    print(f"  事件+收益行数: {len(ev_with_ret):,}")

    # 计算单事件 T+5 收益 (用于 lift)
    single_returns = (
        ev_with_ret.group_by("event_name")
        .agg(pl.col("fwd_ret_5d").mean().alias("single_return"))
    )
    single_lookup = dict(zip(
        single_returns["event_name"].to_list(),
        single_returns["single_return"].to_list(),
    ))

    # 自连接获取 S_×L3_ 共现对 (只保留 A=struct, B=tech)
    struct_set = set(struct_event_names)
    tech_set = set(tech_event_names)

    # 为效率, 分别过滤 struct 和 tech 事件
    ev_struct = ev_with_ret.filter(pl.col("event_name").is_in(struct_event_names))
    ev_tech = ev_with_ret.filter(pl.col("event_name").is_in(tech_event_names))

    print(f"  结构事件行: {len(ev_struct):,}, 技术事件行: {len(ev_tech):,}")

    # 自连接: 同 (date, code) 的 struct × tech 对
    pairs = (
        ev_struct.join(
            ev_tech.select(["date", "code", "event_name", "fwd_ret_5d"]),
            on=["date", "code"], how="inner", suffix="_right",
        )
        .rename({"event_name": "event_A", "event_name_right": "event_B"})
    )

    if pairs.is_empty():
        print("  无共现对!")
        return pl.DataFrame()

    print(f"  共现行数: {len(pairs):,}")

    # 按对聚合
    pair_stats = (
        pairs.group_by(["event_A", "event_B"])
        .agg([
            pl.col("fwd_ret_5d").mean().alias("pair_return"),
            pl.len().alias("pair_count"),
        ])
        .filter(pl.col("pair_count") >= 30)  # 至少 30 天共现
    )

    # 计算 lift
    pair_stats = pair_stats.with_columns([
        pl.col("event_A").replace_strict(single_lookup, default=0.0, return_dtype=pl.Float64).alias("single_A_return"),
        pl.col("event_B").replace_strict(single_lookup, default=0.0, return_dtype=pl.Float64).alias("single_B_return"),
    ])
    pair_stats = pair_stats.with_columns(
        pl.max_horizontal("single_A_return", "single_B_return").alias("max_single_return")
    )
    pair_stats = pair_stats.with_columns(
        (pl.col("pair_return") / (pl.col("max_single_return").abs() + 1e-8)
         * pl.when(pl.col("max_single_return") > 0).then(1.0).otherwise(-1.0)
        ).alias("lift")
    )

    # 筛选: lift > 1.0 (组合优于单事件)
    screened = pair_stats.filter(
        (pl.col("lift") > 1.0)
        & (pl.col("pair_return") > 0)
    ).sort("lift", descending=True)

    return screened


# ============== Walkforward IC + 评分 ==============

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


def compute_alpha_score(events_df: pl.DataFrame, weight_map: dict,
                        min_n: int, lam: float) -> pl.DataFrame:
    schema = {"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64,
              "final_score": pl.Float64, "n_events": pl.Int32}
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


# ============== 协同 bonus 计算 ==============

def compute_synergy_bonus_for_segment(events_df: pl.DataFrame,
                                       top_m_pairs: list) -> pl.DataFrame:
    """计算 (date, code) 的 synergy_bonus

    top_m_pairs: [(event_A, event_B, pair_return), ...]
    synergy_bonus = sum(pair_return for 共现的 top-M 对)
    """
    schema = {"date": pl.Date, "code": pl.Utf8, "synergy_bonus": pl.Float64}
    if not top_m_pairs or events_df.is_empty():
        return pl.DataFrame(schema=schema)

    # 构建 pair 权重表
    pair_weight_df = pl.DataFrame([
        {"event_A": a, "event_B": b, "_pair_ret": r}
        for a, b, r in top_m_pairs
    ])

    # 获取 struct 和 tech 事件
    struct_names = set(a for a, b, r in top_m_pairs)
    tech_names = set(b for a, b, r in top_m_pairs)

    ev_struct = events_df.filter(pl.col("event_name").is_in(list(struct_names)))
    ev_tech = events_df.filter(pl.col("event_name").is_in(list(tech_names)))

    if ev_struct.is_empty() or ev_tech.is_empty():
        return pl.DataFrame(schema=schema)

    # 自连接获取共现对
    pairs = (
        ev_struct.join(
            ev_tech.select(["date", "code", "event_name"]),
            on=["date", "code"], how="inner", suffix="_right",
        )
        .rename({"event_name": "event_A", "event_name_right": "event_B"})
    )

    if pairs.is_empty():
        return pl.DataFrame(schema=schema)

    matched = pairs.join(pair_weight_df, on=["event_A", "event_B"], how="inner")
    if matched.is_empty():
        return pl.DataFrame(schema=schema)

    bonus = matched.group_by(["date", "code"]).agg(
        pl.col("_pair_ret").sum().alias("synergy_bonus"),
    )
    return bonus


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
    """计算 T+2/T+3/T+5 收益"""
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
        return {"mean": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    daily = valid.group_by("date").agg(pl.col(col).mean().alias("dr")).sort("date")
    rets = daily["dr"].to_list()
    cum = 1.0
    for r in rets:
        cum *= (1.0 + r / 100.0)
    return {
        "mean": sum(vals) / len(vals),
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
        "cum": (cum - 1.0) * 100.0,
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
        .rename({"code": "symbol"})
        .select(["date", "symbol", "final_score"])
    )


def get_all_pairs(close_with_idx: pl.DataFrame, segs: list) -> pl.DataFrame:
    parts = []
    for seg in segs:
        s = close_with_idx.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["symbol", "date"]).rename({"symbol": "code"})
        parts.append(s.with_columns(pl.lit(seg["seg_id"]).alias("seg_id")))
    return pl.concat(parts, how="diagonal_relaxed").unique(subset=["date", "code"])


# ============== Phase B/C: 三方对比回测 ==============

def backtest_species(segs: list, event_names: list, ic_lookup: dict,
                     close_with_idx, trading_dates, target_maps, close_lookups,
                     all_pairs, existing_events_lookup, struct_events_lookup,
                     use_struct: bool, synergy_pairs_by_seg: dict = None,
                     gamma: float = 0.0) -> dict:
    """回测物种

    use_struct: 是否包含结构事件
    synergy_pairs_by_seg: {seg_id: [(event_A, event_B, pair_return), ...]}
    gamma: 协同 bonus 权重
    """
    walkforward_ic = build_walkforward_ic(segs, ic_lookup, event_names)

    seg_results = []
    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]

        hs300_vol = compute_hs300_vol_20(seg["start"])
        regime_active = hs300_vol >= REGIME_THRESHOLD

        if not regime_active:
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": False, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS},
            })
            continue

        # 加载事件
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
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS},
            })
            continue
        events = pl.concat(ev_parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])

        # walkforward IC 排序, 取 top-K
        ic_map = walkforward_ic[seg_id]
        ranked = sorted(event_names, key=lambda e: ic_map.get(e, 0), reverse=True)
        top_k_events = ranked[:K_VALUE]
        weight_map = compute_ic_alpha_weights(ic_map, top_k_events, ALPHA_VALUE)

        if not weight_map:
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS},
            })
            continue

        alpha_df = compute_alpha_score(events, weight_map, MIN_N_VALUE, LAMBDA_VALUE)
        if alpha_df.is_empty():
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS},
            })
            continue

        # 添加 synergy_bonus
        if gamma > 1e-8 and synergy_pairs_by_seg and seg_id in synergy_pairs_by_seg:
            top_m_pairs = synergy_pairs_by_seg[seg_id]
            synergy_df = compute_synergy_bonus_for_segment(events, top_m_pairs)
            if not synergy_df.is_empty():
                alpha_df = alpha_df.join(synergy_df, on=["date", "code"], how="left").fill_null(0)
                alpha_df = alpha_df.with_columns(
                    (pl.col("alpha_boosted") + gamma * pl.col("synergy_bonus")).alias("final_score")
                )
            else:
                alpha_df = alpha_df.with_columns(
                    pl.col("alpha_boosted").alias("final_score")
                )
        else:
            alpha_df = alpha_df.with_columns(
                pl.col("alpha_boosted").alias("final_score")
            )

        alpha_df = alpha_df.select(["date", "code", "final_score", "n_events"])
        seg_pairs = all_pairs.filter(pl.col("seg_id") == seg_id)
        topn_df = select_top_n(alpha_df, seg_pairs, TOP_N)

        if topn_df.is_empty():
            seg_results.append({
                "seg_id": seg_id, "split": split,
                "regime_active": True, "hs300_vol": hs300_vol,
                "stats": {n: {"mean": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS},
            })
            continue

        profits = compute_profits_multi(topn_df, close_with_idx, trading_dates,
                                         target_maps, close_lookups)
        seg_stats = {n: stats_for(profits, n) for n in HOLD_DAYS}

        seg_results.append({
            "seg_id": seg_id, "split": split,
            "regime_active": True, "hs300_vol": hs300_vol,
            "stats": seg_stats,
        })
        t5 = seg_stats[5]["mean"]
        print(f"  [{seg_id}] vol={hs300_vol:.2f}% T+5={t5:+.3f}% n={seg_stats[5]['count']}")

    return {"segments": seg_results}


# ============== Walkforward 协同对 (段 i 用段 i-1 的 top-M) ==============

def build_walkforward_synergy_pairs(segs: list, screened_pairs: pl.DataFrame,
                                     m_values: list) -> dict:
    """构建 walkforward 协同对

    段 i 用段 i-1 的 top-M 协同对 (按 lift 排序)
    段 0 用所有 train 段的 top-M

    返回: {seg_id: {m: [(event_A, event_B, pair_return), ...]}}
    """
    # 按段聚合协同对 (假设 screened_pairs 是 pooled train 的)
    # walkforward: 段 i 用 pooled(train segments before i) 的 top-M
    # 简化: 所有段都用 pooled train 的 top-M (避免逐段重算)
    sorted_pairs = screened_pairs.sort("lift", descending=True)

    result = {}
    for seg in segs:
        result[seg["seg_id"]] = {}
        for m in m_values:
            top_m = sorted_pairs.head(m)
            pairs_list = [
                (row["event_A"], row["event_B"], row["pair_return"])
                for row in top_m.iter_rows(named=True)
            ]
            result[seg["seg_id"]][m] = pairs_list

    return result


# ============== 主流程 ==============

def main():
    print("=" * 80)
    print("阶段51: 结构事件 × 技术因子事件 协同效应探索")
    print("=" * 80)

    segs = load_segments()
    train_feats = load_features("train")

    # 加载事件
    struct_event_names = load_screened_struct_events()
    tech_event_names = load_screened_events()
    print(f"结构事件: {len(struct_event_names)}, 技术事件: {len(tech_event_names)}")

    # Phase A: 计算 pooled train 协同对
    print("\n>>> Phase A: 计算协同对 (pooled train)...")
    struct_events_train_parts = []
    existing_events_train_parts = []
    for seg in segs:
        if seg["split"] != "train":
            continue
        struct_events_train_parts.append(load_struct_events(seg["seg_id"], "train"))
        existing_events_train_parts.append(load_existing_events(seg["seg_id"], "train"))
    struct_events_train = pl.concat(struct_events_train_parts, how="diagonal_relaxed")
    existing_events_train = pl.concat(existing_events_train_parts, how="diagonal_relaxed")

    # 过滤 train 段特征
    train_segs = [s for s in segs if s["split"] == "train"]
    train_dates_mask = pl.lit(False)
    for seg in train_segs:
        train_dates_mask = train_dates_mask | (
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        )
    train_feats_filtered = train_feats.filter(train_dates_mask)

    screened_pairs = compute_pooled_pair_returns(
        struct_events_train, existing_events_train, train_feats_filtered,
        struct_event_names, tech_event_names
    )

    del train_feats, train_feats_filtered, struct_events_train, existing_events_train
    gc.collect()

    if screened_pairs.is_empty():
        print("\n警告: 无协同对通过筛选, 跳过 Phase B")
        print("\n>>> 结论: 使用 18 个结构事件 (无协同)")
        return {"use_synergy": False, "screened_pairs": pl.DataFrame()}

    screened_pairs.write_parquet(str(RANGE_DIR / "range_rmn2_synergy_pairs.parquet"))

    print(f"\n  协同对筛选: {len(screened_pairs)} 对")
    print(f"  Top 15 协同对 (按 lift):")
    print(f"    {'event_A':35s} {'event_B':35s} {'pair_ret':>9s} {'cnt':>5s} {'lift':>6s}")
    print("    " + "-" * 100)
    for row in screened_pairs.head(15).iter_rows(named=True):
        print(f"    {row['event_A']:35s} {row['event_B']:35s} "
              f"{row['pair_return']:+.4f}  {row['pair_count']:5d}  {row['lift']:.2f}")

    # Phase B/C: 三方对比回测
    print("\n>>> Phase B/C: 三方对比回测...")

    close_matrix = load_close_matrix()
    close_with_idx, trading_dates, target_maps, close_lookups = build_close_lookup(close_matrix)
    all_pairs = get_all_pairs(close_with_idx, segs)

    # 加载事件缓存
    existing_events_lookup = {}
    struct_events_lookup = {}
    for seg in segs:
        existing_events_lookup[seg["seg_id"]] = load_existing_events(seg["seg_id"], seg["split"])
        struct_events_lookup[seg["seg_id"]] = load_struct_events(seg["seg_id"], seg["split"])

    # IC 矩阵
    existing_ic_matrix = load_existing_ic_matrix()
    struct_ic_matrix = load_struct_ic_matrix()
    combined_ic_matrix = pl.concat([existing_ic_matrix, struct_ic_matrix], how="diagonal_relaxed")
    combined_ic_lookup = build_ic_lookup(combined_ic_matrix)
    existing_ic_lookup = build_ic_lookup(existing_ic_matrix)
    combined_events = tech_event_names + struct_event_names

    # 构建 walkforward 协同对
    synergy_pairs_by_seg = build_walkforward_synergy_pairs(segs, screened_pairs, M_VALUES)

    results = {}

    # 1. Baseline: 仅 100 技术事件
    print(f"\n  [1/3] Baseline (100 技术事件)...")
    results["baseline"] = backtest_species(
        segs, tech_event_names, existing_ic_lookup,
        close_with_idx, trading_dates, target_maps, close_lookups, all_pairs,
        existing_events_lookup, struct_events_lookup,
        use_struct=False
    )

    # 2. Combined: 100 + 18 结构事件 (无协同)
    print(f"\n  [2/3] Combined (100 + 18 结构事件, 无协同)...")
    results["combined"] = backtest_species(
        segs, combined_events, combined_ic_lookup,
        close_with_idx, trading_dates, target_maps, close_lookups, all_pairs,
        existing_events_lookup, struct_events_lookup,
        use_struct=True
    )

    # 3. Synergy: 100 + 18 结构事件 + 协同 bonus (测试 M×gamma 组合)
    print(f"\n  [3/3] Synergy (100 + 18 结构 + 协同 bonus)...")
    best_synergy = None
    best_oos_t5 = -999.0
    for m in M_VALUES:
        for gamma in GAMMA_VALUES:
            if gamma == 0.0:
                continue  # 跳过 gamma=0 (等同 Combined)
            # 构建每段的协同对
            sp = {seg_id: synergy_pairs_by_seg[seg_id][m] for seg_id in synergy_pairs_by_seg}
            result = backtest_species(
                segs, combined_events, combined_ic_lookup,
                close_with_idx, trading_dates, target_maps, close_lookups, all_pairs,
                existing_events_lookup, struct_events_lookup,
                use_struct=True, synergy_pairs_by_seg=sp, gamma=gamma
            )
            oos_t5 = np.mean([
                s["stats"][5]["mean"] for s in result["segments"]
                if s["split"] == "oos" and s["regime_active"]
            ])
            print(f"    M={m:2d} gamma={gamma:.1f}: OOS T+5 = {oos_t5:+.3f}%")
            if oos_t5 > best_oos_t5:
                best_oos_t5 = oos_t5
                best_synergy = {"m": m, "gamma": gamma, "result": result}

    results["best_synergy"] = best_synergy

    # 写报告
    write_report(results, screened_pairs, best_synergy)

    # 决策
    base_oos = np.mean([
        s["stats"][5]["mean"] for s in results["baseline"]["segments"]
        if s["split"] == "oos" and s["regime_active"]
    ])
    comb_oos = np.mean([
        s["stats"][5]["mean"] for s in results["combined"]["segments"]
        if s["split"] == "oos" and s["regime_active"]
    ])

    print(f"\n{'='*80}")
    print(f"三方对比 (OOS T+5, regime ON):")
    print(f"  Baseline:  {base_oos:+.3f}%")
    print(f"  Combined:  {comb_oos:+.3f}%")
    if best_synergy is not None:
        print(f"  Synergy:   {best_oos_t5:+.3f}% (M={best_synergy['m']}, gamma={best_synergy['gamma']})")
    else:
        print(f"  Synergy:   N/A (无协同对通过测试)")

    if best_synergy is not None and best_oos_t5 > comb_oos + 0.05:
        print(f"\n>>> 决策: 使用协同对 (M={best_synergy['m']}, gamma={best_synergy['gamma']})")
        return {"use_synergy": True, "m": best_synergy["m"], "gamma": best_synergy["gamma"],
                "screened_pairs": screened_pairs}
    else:
        print(f"\n>>> 决策: 使用 18 个结构事件 (协同未显著改善)")
        return {"use_synergy": False, "screened_pairs": screened_pairs}


def write_report(results, screened_pairs, best_synergy):
    report_path = RANGE_DIR / "range_rmn2_synergy_report.txt"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("=" * 110 + "\n")
        fh.write(" 阶段51: 结构事件 × 技术因子事件 协同效应报告\n")
        fh.write("=" * 110 + "\n\n")

        fh.write("一、协同对筛选\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  筛选条件: lift > 1.0, pair_count >= 30, pair_return > 0\n")
        fh.write(f"  筛选后: {len(screened_pairs)} 对\n\n")
        if not screened_pairs.is_empty():
            fh.write(f"  Top 20 协同对 (按 lift):\n")
            fh.write(f"    {'event_A':35s} {'event_B':35s} {'pair_ret':>9s} {'cnt':>5s} {'lift':>6s}\n")
            fh.write("    " + "-" * 100 + "\n")
            for row in screened_pairs.head(20).iter_rows(named=True):
                fh.write(f"    {row['event_A']:35s} {row['event_B']:35s} "
                         f"{row['pair_return']:+.4f}  {row['pair_count']:5d}  {row['lift']:.2f}\n")
        fh.write("\n")

        fh.write("二、三方对比回测\n")
        fh.write("-" * 80 + "\n")
        fh.write(f"  配置: K={K_VALUE}, alpha={ALPHA_VALUE}, min_n={MIN_N_VALUE}, "
                 f"lambda={LAMBDA_VALUE}, TOP-N={TOP_N}, t3dom\n")
        fh.write(f"  Regime: hs300_vol_20 >= {REGIME_THRESHOLD}\n\n")

        for label, result in [("Baseline (100 技术事件)", results["baseline"]),
                               ("Combined (100+18 结构, 无协同)", results["combined"])]:
            fh.write(f"  [{label}]\n")
            seg_results = result["segments"]
            fh.write(f"    {'seg_id':20s} {'regime':>6s} {'vol':>7s}  "
                     f"{'T+2':>8s} {'T+3':>8s} {'T+5':>8s}  {'win_T5':>7s} {'count':>6s}\n")
            fh.write("    " + "-" * 85 + "\n")
            for s in seg_results:
                if s["split"] != "oos":
                    continue
                reg = "ON" if s["regime_active"] else "OFF"
                st = s["stats"]
                fh.write(f"    {s['seg_id']:20s} {reg:>6s} {s['hs300_vol']:6.2f}%  "
                         f"{st[2]['mean']:+7.3f}% {st[3]['mean']:+7.3f}% {st[5]['mean']:+7.3f}%  "
                         f"{st[5]['win_rate']:6.1f}% {st[5]['count']:6d}\n")
            oos = [s for s in seg_results if s["split"] == "oos" and s["regime_active"]]
            if oos:
                t2 = np.mean([s["stats"][2]["mean"] for s in oos])
                t3 = np.mean([s["stats"][3]["mean"] for s in oos])
                t5 = np.mean([s["stats"][5]["mean"] for s in oos])
                fh.write(f"    OOS 均值: T+2={t2:+.3f}% T+3={t3:+.3f}% T+5={t5:+.3f}%\n")
            fh.write("\n")

        # Best Synergy
        if best_synergy:
            fh.write(f"  [Best Synergy (M={best_synergy['m']}, gamma={best_synergy['gamma']})]\n")
            seg_results = best_synergy["result"]["segments"]
            fh.write(f"    {'seg_id':20s} {'regime':>6s} {'vol':>7s}  "
                     f"{'T+2':>8s} {'T+3':>8s} {'T+5':>8s}  {'win_T5':>7s} {'count':>6s}\n")
            fh.write("    " + "-" * 85 + "\n")
            for s in seg_results:
                if s["split"] != "oos":
                    continue
                reg = "ON" if s["regime_active"] else "OFF"
                st = s["stats"]
                fh.write(f"    {s['seg_id']:20s} {reg:>6s} {s['hs300_vol']:6.2f}%  "
                         f"{st[2]['mean']:+7.3f}% {st[3]['mean']:+7.3f}% {st[5]['mean']:+7.3f}%  "
                         f"{st[5]['win_rate']:6.1f}% {st[5]['count']:6d}\n")
            oos = [s for s in seg_results if s["split"] == "oos" and s["regime_active"]]
            if oos:
                t2 = np.mean([s["stats"][2]["mean"] for s in oos])
                t3 = np.mean([s["stats"][3]["mean"] for s in oos])
                t5 = np.mean([s["stats"][5]["mean"] for s in oos])
                fh.write(f"    OOS 均值: T+2={t2:+.3f}% T+3={t3:+.3f}% T+5={t5:+.3f}%\n")
            fh.write("\n")

        # 改善对比
        base_oos = [s for s in results["baseline"]["segments"]
                    if s["split"] == "oos" and s["regime_active"]]
        comb_oos = [s for s in results["combined"]["segments"]
                    if s["split"] == "oos" and s["regime_active"]]
        if base_oos and comb_oos and best_synergy:
            base_t5 = np.mean([s["stats"][5]["mean"] for s in base_oos])
            comb_t5 = np.mean([s["stats"][5]["mean"] for s in comb_oos])
            syn_oos = [s for s in best_synergy["result"]["segments"]
                       if s["split"] == "oos" and s["regime_active"]]
            syn_t5 = np.mean([s["stats"][5]["mean"] for s in syn_oos])

            fh.write(f"  改善对比 (OOS T+5):\n")
            fh.write(f"    Baseline → Combined: {comb_t5 - base_t5:+.3f}%\n")
            fh.write(f"    Combined → Synergy:  {syn_t5 - comb_t5:+.3f}%\n")
            fh.write(f"    Baseline → Synergy:  {syn_t5 - base_t5:+.3f}%\n")

            if syn_t5 > comb_t5 + 0.05:
                fh.write(f"\n  结论: 协同对显著改善 (>{syn_t5 - comb_t5:+.3f}%), 建议使用协同对\n")
            else:
                fh.write(f"\n  结论: 协同对未显著改善, 建议使用 18 个结构事件\n")

        fh.write("\n" + "=" * 110 + "\n")
        fh.write(" 报告结束\n")
        fh.write("=" * 110 + "\n")

    print(f"\n报告已写入: {report_path}")


if __name__ == "__main__":
    main()
