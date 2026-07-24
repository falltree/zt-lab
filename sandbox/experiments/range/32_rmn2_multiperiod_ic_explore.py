"""阶段32: RMN v2 多周期IC融合 — 重新计算 T+2/T+3/T+4/T+5 IC 并融合

背景:
  - 当前IC矩阵仅 T+3, 100 events × 14 segments
  - 16个优化方向全部失败 (Scripts 25-31)
  - combo 事件参数空间已穷尽
  - 多周期IC融合是全新方向: 利用多持仓周期IC的交叉信息

假设:
  - 在多个持仓周期都有正IC的事件更稳健
  - T+3是目标持仓, 其他周期提供补充信号
  - 融合可能: 1) 提升信号质量 2) 过滤T+3特有噪声

IC计算方法 (复现 Script 16 方法论):
  - 日内横截面 Spearman 秩相关
  - 事件触发 (0/1) vs 前向收益 (ret_t+n)
  - 过滤: 每日 ≥30 股, ≥5 触发, 段内 ≥10 有效日
  - 段IC = 日IC均值

融合策略:
  multi_avg:     fused = (ic_t2 + ic_t3 + ic_t4 + ic_t5) / 4
  multi_t3dom:   fused = 0.5*t3 + 0.2*t2 + 0.2*t4 + 0.1*t5
  multi_posboost: fused = ic_t3 × (1 + 0.1 × count_positive)
                 count_positive = 4周期中正IC数量 (0~4)
                 → T+3 主导, 多周期一致性提供 boost (1.0x~1.4x)

5 变体:
  rmn2_log_min_n3_multi_avg:      等权平均融合
  rmn2_log_min_n3_multi_t3dom:    T+3主导加权融合
  rmn2_log_min_n3_multi_posboost: T+3 × 多周期正IC boost
  rmn2_log_min_n3_l11:            λ=1.1 baseline (仅T+3 IC)
  rmn2_random_fixed:              确定性随机基线

输入:
  range_rmn2_single_ic_matrix.parquet  (T+3 IC, 用于 baseline)
  range_rmn2_screened_singles.parquet  (100 事件列表)
  range_rmn2_events_{train,oos}.parquet
  range_close_matrix.parquet
  range_segments.parquet

输出:
  range_rmn2_multi_ic_matrix.parquet          (多周期IC矩阵)
  range_rmn2_multiperiod_ic_explore_report.txt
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
IC_PERIODS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N_DEFAULT = 20
MIN_SAMPLE_COUNT = 30
MIN_ACTIVE_PER_DAY = 5
MIN_VALID_DAYS = 10

VARIANTS = ["rmn2_log_min_n3_multi_avg", "rmn2_log_min_n3_multi_t3dom",
            "rmn2_log_min_n3_multi_posboost", "rmn2_log_min_n3_l11",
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


def load_screened_events() -> list:
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    return df.select("event_name").to_series().to_list()


def load_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


# ============== Phase A: 多周期IC计算 ==============

def compute_forward_returns(close_df: pl.DataFrame) -> pl.DataFrame:
    """在 close_df 上计算 T+2/T+3/T+4/T+5 前向收益"""
    df = close_df.sort(["symbol", "date"])
    for n in IC_PERIODS:
        df = df.with_columns(
            (pl.col("close").shift(-n).over("symbol") / pl.col("close") - 1).alias(f"ret_t{n}")
        )
    return df


def compute_daily_ic(joined: pl.DataFrame, event_col: str = "_ev_active") -> pl.DataFrame:
    """计算日内 Spearman IC (4个持仓周期同时计算)

    返回: 每日 IC DataFrame, 含 ic_t2, ic_t3, ic_t4, ic_t5
    """
    valid = joined.filter(
        pl.col("ret_t2").is_not_null()
        & pl.col("ret_t3").is_not_null()
        & pl.col("ret_t4").is_not_null()
        & pl.col("ret_t5").is_not_null()
    )

    if valid.is_empty():
        return pl.DataFrame()

    daily = (
        valid.group_by("date")
        .agg([
            pl.corr(
                pl.col(event_col).rank(method="ordinal").cast(pl.Float64),
                pl.col("ret_t2").rank(method="ordinal").cast(pl.Float64),
            ).alias("ic_t2"),
            pl.corr(
                pl.col(event_col).rank(method="ordinal").cast(pl.Float64),
                pl.col("ret_t3").rank(method="ordinal").cast(pl.Float64),
            ).alias("ic_t3"),
            pl.corr(
                pl.col(event_col).rank(method="ordinal").cast(pl.Float64),
                pl.col("ret_t4").rank(method="ordinal").cast(pl.Float64),
            ).alias("ic_t4"),
            pl.corr(
                pl.col(event_col).rank(method="ordinal").cast(pl.Float64),
                pl.col("ret_t5").rank(method="ordinal").cast(pl.Float64),
            ).alias("ic_t5"),
            pl.col(event_col).sum().cast(pl.Int32).alias("_n_active"),
            pl.len().alias("_n_total"),
        ])
        .filter(
            (pl.col("_n_total") >= MIN_SAMPLE_COUNT)
            & (pl.col("_n_active") >= MIN_ACTIVE_PER_DAY)
            & pl.col("ic_t3").is_not_null()
            & pl.col("ic_t3").is_finite()
        )
    )
    return daily


def compute_multiperiod_ic_matrix(event_names: list, segs: list,
                                   close_with_fwd: pl.DataFrame) -> pl.DataFrame:
    """计算多周期IC矩阵: 100 events × 14 segments × 4 holding periods"""
    results = []

    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]

        seg_close = close_with_fwd.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol", "ret_t2", "ret_t3", "ret_t4", "ret_t5"])

        events = load_events_for_segment(seg_id, split)

        for event_name in event_names:
            ev_triggers = (
                events.filter(pl.col("event_name") == event_name)
                .select(["date", "code"])
                .unique()
                .with_columns(pl.lit(1).cast(pl.Int8).alias("_ev_active"))
            )

            if ev_triggers.is_empty():
                results.append({
                    "event_name": event_name, "seg_id": seg_id,
                    "ic_t2": 0.0, "ic_t3": 0.0, "ic_t4": 0.0, "ic_t5": 0.0,
                })
                continue

            joined = seg_close.join(
                ev_triggers,
                left_on=["date", "symbol"], right_on=["date", "code"],
                how="left",
            ).with_columns(pl.col("_ev_active").fill_null(0))

            daily = compute_daily_ic(joined)

            if daily.height < MIN_VALID_DAYS:
                ic_t2 = ic_t3 = ic_t4 = ic_t5 = 0.0
            else:
                ic_t2 = float(daily.select(pl.col("ic_t2").mean()).item() or 0.0)
                ic_t3 = float(daily.select(pl.col("ic_t3").mean()).item() or 0.0)
                ic_t4 = float(daily.select(pl.col("ic_t4").mean()).item() or 0.0)
                ic_t5 = float(daily.select(pl.col("ic_t5").mean()).item() or 0.0)

            results.append({
                "event_name": event_name, "seg_id": seg_id,
                "ic_t2": ic_t2, "ic_t3": ic_t3, "ic_t4": ic_t4, "ic_t5": ic_t5,
            })

        print(f"  {seg_id}: {len(event_names)} events done")

    return pl.DataFrame(results)


# ============== Phase B: 融合 Walkforward IC ==============

def build_ic_lookup(ic_matrix_long: pl.DataFrame) -> dict:
    """ic_lookup[event][seg_id] = {ic_t2, ic_t3, ic_t4, ic_t5}"""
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
    """avg_ic_train[event] = {ic_t2, ic_t3, ic_t4, ic_t5} 训练段均值"""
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


def fuse_ic(ic_dict: dict, strategy: str) -> float:
    """融合4周期IC"""
    t2, t3, t4, t5 = ic_dict["ic_t2"], ic_dict["ic_t3"], ic_dict["ic_t4"], ic_dict["ic_t5"]
    if strategy == "avg":
        return (t2 + t3 + t4 + t5) / 4.0
    elif strategy == "t3dom":
        return 0.5 * t3 + 0.2 * t2 + 0.2 * t4 + 0.1 * t5
    elif strategy == "posboost":
        count_pos = sum(1 for x in [t2, t3, t4, t5] if x > 0)
        return t3 * (1.0 + 0.1 * count_pos)
    else:
        raise ValueError(f"Unknown fusion strategy: {strategy}")


def build_walkforward_ic_fused(segs: list, ic_lookup: dict,
                                event_names: list, strategy: str) -> dict:
    """构建融合 walkforward IC (前段IC融合)"""
    seg_order = [s["seg_id"] for s in segs]
    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
    avg_ic_train = compute_avg_ic_train(ic_lookup, event_names, train_seg_ids)

    walkforward_ic = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        wf = {}
        if i == 0:
            for ev in event_names:
                wf[ev] = fuse_ic(avg_ic_train[ev], strategy)
        else:
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                prev_dict = ic_lookup[ev][prev_seg]
                fused = fuse_ic(prev_dict, strategy)
                if abs(fused) < 1e-8:
                    fused = fuse_ic(avg_ic_train[ev], strategy)
                wf[ev] = fused
        walkforward_ic[seg_id] = wf
    return walkforward_ic


def build_walkforward_ic_t3only(segs: list, ic_matrix: pl.DataFrame,
                                 event_names: list) -> dict:
    """标准 T+3 walkforward IC (baseline)"""
    seg_order = [s["seg_id"] for s in segs]
    ic_lookup_t3 = {}
    for row in ic_matrix.iter_rows(named=True):
        ev = row["event_name"]
        ic_lookup_t3[ev] = {sid: row[sid] for sid in seg_order}
        ic_lookup_t3[ev]["avg_ic_train"] = row["avg_ic_train"]

    train_seg_ids = [s["seg_id"] for s in segs if s["split"] == "train"]
    walkforward_ic = {}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        wf = {}
        if i == 0:
            for ev in event_names:
                wf[ev] = ic_lookup_t3[ev]["avg_ic_train"]
        else:
            prev_seg = seg_order[i - 1]
            for ev in event_names:
                prev_ic = ic_lookup_t3[ev][prev_seg]
                wf[ev] = prev_ic if abs(prev_ic) > 1e-8 else ic_lookup_t3[ev]["avg_ic_train"]
        walkforward_ic[seg_id] = wf
    return walkforward_ic


# ============== Scoring ==============

def compute_alpha_log_min_n(events_df, event_names, ic_map, min_n=3, lam=1.0):
    """标准 log boost + min_n 过滤"""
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

def generate_top20(segs: list, ic_matrix_t3: pl.DataFrame,
                    ic_matrix_long: pl.DataFrame, close_df: pl.DataFrame,
                    event_names: list):
    print(f"\n生成 multiperiod IC explore top20: {VARIANTS}")

    # 构建各策略的 walkforward IC
    print("  构建 walkforward IC...")
    wf_avg = build_walkforward_ic_fused(segs, build_ic_lookup(ic_matrix_long),
                                         event_names, "avg")
    wf_t3dom = build_walkforward_ic_fused(segs, build_ic_lookup(ic_matrix_long),
                                           event_names, "t3dom")
    wf_posboost = build_walkforward_ic_fused(segs, build_ic_lookup(ic_matrix_long),
                                              event_names, "posboost")
    wf_l11 = build_walkforward_ic_t3only(segs, ic_matrix_t3, event_names)

    wf_map = {
        "rmn2_log_min_n3_multi_avg": wf_avg,
        "rmn2_log_min_n3_multi_t3dom": wf_t3dom,
        "rmn2_log_min_n3_multi_posboost": wf_posboost,
        "rmn2_log_min_n3_l11": wf_l11,
    }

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

        for variant, wf in wf_map.items():
            lam = 1.1 if variant == "rmn2_log_min_n3_l11" else 1.0
            alpha = compute_alpha_log_min_n(events, event_names, wf.get(seg_id, {}),
                                             min_n=3, lam=lam)
            top20 = select_top_n(alpha, all_pairs, TOP_N_DEFAULT)
            if not top20.is_empty():
                top20.write_parquet(str(RANGE_DIR / f"{variant}_top20_{seg_id}.parquet"))
            ne_str = f"n_ev mean={alpha['n_events'].mean():.1f}" if not alpha.is_empty() else "n_ev=N/A"
            print(f"    {variant}: {len(top20)} rows  ({ne_str})")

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

def write_report(results: dict, segs: list, ic_matrix_long: pl.DataFrame):
    train_segs = [s for s in segs if s["split"] == "train"]
    oos_segs = [s for s in segs if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_multiperiod_ic_explore_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN v2 Multi-Period IC Explore 报告 — T+2/T+3/T+4/T+5 IC 融合\n")
        fh.write(f" 5 变体: {', '.join(VARIANTS)}\n")
        fh.write(" 基线: log_min_n3_l11 (仅T+3 IC, λ=1.1) = +0.305%\n")
        fh.write(" 融合策略:\n")
        fh.write("   avg:      (t2+t3+t4+t5)/4\n")
        fh.write("   t3dom:    0.5*t3+0.2*t2+0.2*t4+0.1*t5\n")
        fh.write("   posboost: t3 × (1+0.1×count_positive)\n")
        fh.write("=" * 100 + "\n\n")

        # IC 相关性分析
        fh.write("=" * 100 + "\n")
        fh.write(" Part 0: 多周期IC相关性分析\n")
        fh.write("=" * 100 + "\n\n")
        ic_corr = ic_matrix_long.select([
            pl.corr("ic_t2", "ic_t3").alias("t2_t3"),
            pl.corr("ic_t3", "ic_t4").alias("t3_t4"),
            pl.corr("ic_t4", "ic_t5").alias("t4_t5"),
            pl.corr("ic_t2", "ic_t5").alias("t2_t5"),
        ])
        fh.write(f"  IC 相关性 (100 events × 14 segments = 1400 样本):\n")
        fh.write(f"    T+2 vs T+3: {ic_corr['t2_t3'][0]:.4f}\n")
        fh.write(f"    T+3 vs T+4: {ic_corr['t3_t4'][0]:.4f}\n")
        fh.write(f"    T+4 vs T+5: {ic_corr['t4_t5'][0]:.4f}\n")
        fh.write(f"    T+2 vs T+5: {ic_corr['t2_t5'][0]:.4f}\n")

        # 多周期正IC一致性
        ic_long = ic_matrix_long.with_columns(
            pl.sum_horizontal([
                (pl.col("ic_t2") > 0).cast(pl.Int32),
                (pl.col("ic_t3") > 0).cast(pl.Int32),
                (pl.col("ic_t4") > 0).cast(pl.Int32),
                (pl.col("ic_t5") > 0).cast(pl.Int32),
            ]).alias("n_pos_periods")
        )
        consistency = ic_long.group_by("n_pos_periods").agg(
            pl.len().alias("count"),
            pl.col("ic_t3").mean().alias("mean_ic_t3"),
        ).sort("n_pos_periods")
        fh.write(f"\n  多周期正IC一致性分布:\n")
        fh.write(f"    {'n_pos':>6} {'count':>8} {'pct':>8} {'mean_ic_t3':>12}\n")
        total = ic_long.height
        for row in consistency.iter_rows(named=True):
            fh.write(f"    {row['n_pos_periods']:>6} {row['count']:>8} {row['count']/total*100:>7.1f}% {fmt_pct(row['mean_ic_t3']):>12}\n")
        fh.write("\n")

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
        for variant in ["rmn2_log_min_n3_multi_avg", "rmn2_log_min_n3_multi_t3dom",
                         "rmn2_log_min_n3_multi_posboost", "rmn2_log_min_n3_l11"]:
            t3 = oos_summary[variant]["t3_mean"]
            ok = (t3 > 0) and (t3 > random_t3)
            fh.write(f"  {variant:<36} T+3={fmt_pct(t3):>10}  >0={t3 > 0}  "
                     f">random={t3 > random_t3}  {'✓' if ok else '✗'}\n")
        best_combo = max([oos_summary[v]["t3_mean"] for v in
                          ["rmn2_log_min_n3_multi_avg", "rmn2_log_min_n3_multi_t3dom",
                           "rmn2_log_min_n3_multi_posboost", "rmn2_log_min_n3_l11"]])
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
            "v6": {"rmn2_boost_log": +0.284},
            "v8": {"rmn2_log_min_n2": +0.289},
            "v9": {"rmn2_log_min_n3": +0.309},
            "v12": {"rmn2_log_min_n3_det": +0.303},
            "v13": {"rmn2_log_min_n3_l11": +0.305},
            "v15": {"rmn2_log_min_n3_stab3": +0.290},
            "v16": {"rmn2_log_min_n3_icpow2": +0.248},
            "v17": {"rmn2_log_min_n3_noboost": +0.267},
            "v18": {"rmn2_log_min_n3_l12": +0.303},
            "v19": {},
        }
        for variant, s in oos_summary.items():
            all_versions["v19"][variant] = s["t3_mean"]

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
        t_avg = oos_summary.get("rmn2_log_min_n3_multi_avg", {}).get("t3_mean", 0)
        t_t3dom = oos_summary.get("rmn2_log_min_n3_multi_t3dom", {}).get("t3_mean", 0)
        t_posboost = oos_summary.get("rmn2_log_min_n3_multi_posboost", {}).get("t3_mean", 0)
        fh.write(f" 1. 多周期IC融合 vs T+3 only:\n")
        fh.write(f"    T+3 only (l11):        {fmt_pct(t_l11)}\n")
        fh.write(f"    avg (等权):            {fmt_pct(t_avg)}\n")
        fh.write(f"    t3dom (T+3主导):       {fmt_pct(t_t3dom)}\n")
        fh.write(f"    posboost (正IC boost): {fmt_pct(t_posboost)}\n")
        fh.write(f" 2. IC相关性影响:\n")
        fh.write(f"    T+2-T+3 corr: {ic_corr['t2_t3'][0]:.4f}\n")
        fh.write(f"    T+3-T+4 corr: {ic_corr['t3_t4'][0]:.4f}\n")
        fh.write(f"    → 高相关意味着融合可能只是重复T+3信号\n")
        fh.write(f"    → 低相关意味着其他周期提供独立信息\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段32: RMN v2 Multi-Period IC Explore — T+2/T+3/T+4/T+5 IC 融合")
    print("=" * 70)

    segs = load_segments()
    close_df = load_close_matrix()
    ic_matrix_t3 = load_ic_matrix()
    event_names = load_screened_events()
    print(f"事件数: {len(event_names)}, 段数: {len(segs)}")
    print(f"close_matrix: {close_df.height:,} rows")

    # Phase A: 计算多周期IC矩阵
    multi_ic_path = RANGE_DIR / "range_rmn2_multi_ic_matrix.parquet"
    if multi_ic_path.exists():
        print(f"\n[Phase A] 加载已有多周期IC矩阵: {multi_ic_path}")
        ic_matrix_long = pl.read_parquet(str(multi_ic_path))
        print(f"  {ic_matrix_long.height} rows")
    else:
        print(f"\n[Phase A] 计算多周期IC矩阵 (T+2/T+3/T+4/T+5)...")
        print("  预计算前向收益...")
        close_with_fwd = compute_forward_returns(close_df)
        print(f"  完成: {close_with_fwd.height:,} rows")

        print("  计算IC (100 events × 14 segments × 4 periods)...")
        ic_matrix_long = compute_multiperiod_ic_matrix(event_names, segs, close_with_fwd)
        ic_matrix_long.write_parquet(str(multi_ic_path))
        print(f"  保存: {multi_ic_path}")
        del close_with_fwd
        gc.collect()

    # Phase B: 生成 TOP20
    print(f"\n[Phase B] 生成 multiperiod IC explore top20...")
    generate_top20(segs, ic_matrix_t3, ic_matrix_long, close_df, event_names)

    # Phase C: 回测
    print(f"\n[Phase C] 回测 (预计算 close_with_idx)...")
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
        print(f"  {seg_id} done")

    print(f"\n[Phase D] 写报告...")
    write_report(results, segs, ic_matrix_long)

    print("=" * 70)
    print(" 阶段32完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
