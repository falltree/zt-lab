"""阶段53: 生成 Range Species v1.1 Top-20 Parquet (Web 实验页面格式)

背景:
  Script 52 完成了 v1.1 生产物种的 2022-2026 replay (TOP-10)
  用户要求在 web 实验页面显示新物种的 replay top20 列表 (参考 v4/v8 显示模式)
  本脚本生成与 v4/v8 同格式的 parquet, 但使用 TOP-20 选择

输出格式 (与 hunter_v4_top20.parquet 一致):
  列: date, symbol, name, rank, score, species_id, source,
      is_new, consecutive_days, total_days
  - score: alpha_boosted (final_score)
  - species_id: SP_RANGE_V11
  - source: range_v11
  - rank: 每日内按 score 降序排名 (1-20)
  - is_new/consecutive_days/total_days: 上榜天数统计

Replay 范围 (2022-2026, 5 段):
  range_202211, range_202302, range_202305, range_202306, range_202510
  (regime OFF 段 range_202306 自动排除)

冠军配置 (与 v1.1 一致):
  K=70, alpha=0.2, min_n=3, lambda=0.5, TOP-N=20 (web 显示用), t3dom
  Regime: hs300_vol_20 >= 13.5

输出:
  /home/falltree/zt-lab/sandbox/experiments/range_v11_top20.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import math
import os
import gc
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"

# 冠军配置 (与 v1.1 一致, 仅 TOP_N 改为 20 用于 web 显示)
K_VALUE = 70
ALPHA_VALUE = 0.2
MIN_N_VALUE = 3
LAMBDA_VALUE = 0.5
TOP_N = 20  # web 显示用 TOP-20
HOLD_DAYS = [2, 3, 5]
FUSION_WEIGHTS = {"t2": 0.2, "t3": 0.5, "t4": 0.2, "t5": 0.1}
REGIME_THRESHOLD = 13.5

REPLAY_SEG_IDS = ["range_202211", "range_202302", "range_202305", "range_202306", "range_202510"]

SPECIES_ID = "SP_RANGE_V11"
SOURCE = "range_v11"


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


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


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


# ============== Walkforward IC ==============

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


# ============== Close + TOP-N 选择 ==============

def build_close_lookup(close_matrix: pl.DataFrame):
    trading_dates = sorted(close_matrix["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    close_with_idx = close_matrix.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    return close_with_idx, trading_dates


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


# ============== 生成 TOP-20 选择 ==============

def generate_top20_selections(segs: list, replay_seg_ids: list,
                               event_names: list, ic_lookup: dict,
                               close_with_idx,
                               existing_events_lookup, struct_events_lookup) -> pl.DataFrame:
    """生成所有 replay 段的 TOP-20 每日选择"""
    walkforward_ic = build_walkforward_ic(segs, ic_lookup, event_names)

    all_topn = []
    for seg in segs:
        seg_id = seg["seg_id"]
        if seg_id not in replay_seg_ids:
            continue

        hs300_vol = compute_hs300_vol_20(seg["start"])
        regime_active = hs300_vol >= REGIME_THRESHOLD

        if not regime_active:
            print(f"  [{seg_id}] vol={hs300_vol:.2f}% regime=OFF, 跳过")
            continue

        existing_ev = existing_events_lookup.get(seg_id, pl.DataFrame())
        struct_ev = struct_events_lookup.get(seg_id, pl.DataFrame())

        ev_parts = []
        if not existing_ev.is_empty():
            ev_parts.append(existing_ev)
        if not struct_ev.is_empty():
            ev_parts.append(struct_ev)
        if not ev_parts:
            print(f"  [{seg_id}] 无事件, 跳过")
            continue

        events = pl.concat(ev_parts, how="diagonal_relaxed").unique(subset=["date", "code", "event_name"])

        ic_map = walkforward_ic[seg_id]
        ranked = sorted(event_names, key=lambda e: ic_map.get(e, 0), reverse=True)
        top_k_events = ranked[:K_VALUE]
        weight_map = compute_ic_alpha_weights(ic_map, top_k_events, ALPHA_VALUE)

        if not weight_map:
            print(f"  [{seg_id}] 无正权重事件, 跳过")
            continue

        alpha_df = compute_alpha_score(events, weight_map, MIN_N_VALUE, LAMBDA_VALUE)
        if alpha_df.is_empty():
            print(f"  [{seg_id}] 无 alpha 评分, 跳过")
            continue

        seg_pairs = get_seg_pairs(close_with_idx, seg)
        topn_df = select_top_n(alpha_df, seg_pairs, TOP_N)

        if topn_df.is_empty():
            print(f"  [{seg_id}] 无 TOP-{TOP_N} 选择, 跳过")
            continue

        topn_df = topn_df.with_columns(pl.lit(seg_id).alias("seg_id"))
        all_topn.append(topn_df)
        n_days = topn_df["date"].n_unique()
        print(f"  [{seg_id}] vol={hs300_vol:.2f}% regime=ON, "
              f"{len(topn_df)} 行 ({n_days} 天 × TOP-{TOP_N})")

    if not all_topn:
        return pl.DataFrame()

    return pl.concat(all_topn, how="diagonal_relaxed")


# ============== 上榜天数统计 ==============

def add_listing_days(df: pl.DataFrame) -> pl.DataFrame:
    """补充 is_new / consecutive_days / total_days 列

    逻辑与 fix_v4_v8_listing_days.py 一致:
      - total_days: 近 20 个交易日中该股票上榜天数
      - consecutive_days: 从当日往回连续上榜天数
      - is_new: total_days == 1 (首次上榜)
    """
    top20 = df.filter(pl.col("rank") <= 20).select(["date", "symbol"])

    history = defaultdict(set)
    trading_dates = set()
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        history[sym].add(dk)
        trading_dates.add(dk)

    sorted_dates = sorted(trading_dates)

    is_new_map = {}
    consecutive_map = {}
    total_map = {}

    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]

        hist = history.get(sym, {dk})
        recent_dates = [x for x in sorted_dates if x <= dk][-20:]

        total = sum(1 for x in recent_dates if x in hist)
        consecutive = 0
        for x in reversed(recent_dates):
            if x in hist:
                consecutive += 1
            else:
                break

        key = (sym, d)
        is_new_map[key] = total == 1
        consecutive_map[key] = consecutive
        total_map[key] = total

    keys = list(is_new_map.keys())
    listing_df = pl.DataFrame({
        "symbol": [k[0] for k in keys],
        "date": [k[1] for k in keys],
        "is_new": [is_new_map[k] for k in keys],
        "consecutive_days": [consecutive_map[k] for k in keys],
        "total_days": [total_map[k] for k in keys],
    })

    df = df.join(listing_df, on=["symbol", "date"], how="left")
    df = df.with_columns([
        pl.col("is_new").fill_null(False),
        pl.col("consecutive_days").fill_null(0),
        pl.col("total_days").fill_null(0),
    ])
    return df


# ============== 主流程 ==============

def main():
    print("=" * 80)
    print("阶段53: 生成 Range Species v1.1 Top-20 Parquet (Web 实验页面格式)")
    print("=" * 80)

    segs = load_segments()
    print(f"加载 {len(segs)} 段")

    tech_event_names = load_screened_events()
    struct_event_names = load_screened_struct_events()
    combined_event_names = tech_event_names + struct_event_names
    print(f"技术事件: {len(tech_event_names)}, 结构事件: {len(struct_event_names)}, 合计: {len(combined_event_names)}")

    existing_ic_matrix = load_existing_ic_matrix()
    struct_ic_matrix = load_struct_ic_matrix()
    combined_ic_matrix = pl.concat([existing_ic_matrix, struct_ic_matrix], how="diagonal_relaxed")
    combined_ic_lookup = build_ic_lookup(combined_ic_matrix)
    print(f"IC 矩阵: {len(combined_ic_matrix)} 行")

    close_matrix = load_close_matrix()
    close_with_idx, trading_dates = build_close_lookup(close_matrix)
    print(f"Close 矩阵: {len(close_matrix):,} 行, {len(trading_dates)} 交易日")

    # 事件缓存
    existing_events_lookup = {}
    struct_events_lookup = {}
    for seg in segs:
        if seg["seg_id"] in REPLAY_SEG_IDS:
            existing_events_lookup[seg["seg_id"]] = load_events_for_segment(seg["seg_id"], seg["split"])
            struct_events_lookup[seg["seg_id"]] = load_struct_events_for_segment(seg["seg_id"], seg["split"])

    # 生成 TOP-20 选择
    print(f"\n>>> 生成 TOP-{TOP_N} 选择 (Replay {len(REPLAY_SEG_IDS)} 段)...")
    topn_df = generate_top20_selections(
        segs, REPLAY_SEG_IDS, combined_event_names, combined_ic_lookup,
        close_with_idx, existing_events_lookup, struct_events_lookup
    )

    if topn_df.is_empty():
        print("错误: 无 TOP-20 数据生成")
        return

    print(f"\n总行数: {len(topn_df):,}, 日期数: {topn_df['date'].n_unique()}")

    # 添加 name 列
    print(">>> 加载股票名称...")
    name_map = SymbolNameMap.get_name_map()
    topn_df = topn_df.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias("name")
    )

    # 添加 species_id, source 列
    topn_df = topn_df.with_columns([
        pl.lit(SPECIES_ID).alias("species_id"),
        pl.lit(SOURCE).alias("source"),
    ])

    # 计算 rank (每日内按 score 降序排名, cast 为 Int64 与 v4/v8 格式一致)
    topn_df = topn_df.rename({"final_score": "score"})
    topn_df = topn_df.sort(["date", "score"], descending=[False, True])
    topn_df = topn_df.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").cast(pl.Int64).alias("rank")
    )

    # 添加上榜天数统计
    print(">>> 计算上榜天数统计...")
    topn_df = add_listing_days(topn_df)

    # 重排列 (与 v4/v8 格式一致)
    cols = ["date", "symbol", "name", "rank", "score", "species_id", "source",
            "is_new", "consecutive_days", "total_days", "seg_id"]
    topn_df = topn_df.select([c for c in cols if c in topn_df.columns])

    # 保存
    output_path = OUTPUT_DIR / "range_v11_top20.parquet"
    topn_df.write_parquet(str(output_path))
    print(f"\n已保存: {output_path}")
    print(f"  行数: {len(topn_df):,}")
    print(f"  日期范围: {topn_df['date'].min()} ~ {topn_df['date'].max()}")
    print(f"  日期数: {topn_df['date'].n_unique()}")
    print(f"  段数: {topn_df['seg_id'].n_unique()}")

    # 统计
    n_new = topn_df.filter(pl.col("is_new")).height
    avg_consec = topn_df["consecutive_days"].mean()
    avg_total = topn_df["total_days"].mean()
    print(f"\n上榜天数统计:")
    print(f"  首次上榜: {n_new}/{len(topn_df)} ({n_new/len(topn_df)*100:.1f}%)")
    print(f"  平均连续上榜: {avg_consec:.1f} 天")
    print(f"  平均总上榜: {avg_total:.1f} 天")

    # 按段统计
    print(f"\n按段统计:")
    seg_stats = (
        topn_df.group_by("seg_id")
        .agg([
            pl.col("date").n_unique().alias("n_days"),
            pl.len().alias("n_rows"),
            pl.col("score").mean().alias("avg_score"),
            pl.col("is_new").sum().alias("n_new"),
        ])
        .sort("seg_id")
    )
    print(seg_stats)

    print(f"\n{'='*80}")
    print(f"完成! Web 实验页面可加载: range_v11_top20.parquet")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
