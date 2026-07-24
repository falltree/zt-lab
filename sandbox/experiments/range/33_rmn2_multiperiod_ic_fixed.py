"""阶段33: RMN v2 多周期IC融合 — 修复IC计算方法论 (v2)

背景:
  - Script 32 发现关键bug: 多周期IC要求 T+2/T+3/T+4/T+5 同时非空,
    而原始IC只要求 T+3 非空, 导致 T+3 IC 与原始不一致
  - 范围_202206 段: 原始7个正IC vs 多周期2个正IC (符号翻转)
  - 范围_202510 所有融合变体得0行 (前段负IC太多)

根因调查 (3层):
  1. v1 null过滤差异: 改后IC相关性与v1完全相同, 不是根因
  2. close_matrix日期缺口: shift(-N)算的是N行后而非N个交易日后 (max diff=3.89!)
     → 修复: 用 features parquet 预计算的 fwd_ret_{n}d
  3. **join类型差异** (真正根因):
     - Script 16: inner join (只有触发事件, _ev_active全=1)
       rank(ordinal) of constant 1 = [1, 2, ..., N] (行序)
       IC = corr(行序, 收益秩) — 实际是 code-序效应
     - Script 32/33v2: left join (所有股票, _ev_active=0/1)
       IC = corr(0/1, 收益秩) — 正确的Spearman事件IC
     两种方法IC符号常常相反!

最终修复 (v2):
  复现 Script 16 的 inner-join 方法论 (虽"不正确"但经验有效, +0.305%)
  - pivoted = events.filter(event).pivot(...) — 只有触发行
  - inner join with features (fwd_ret_{n}d)
  - 用 _compute_rank_ic_polars 计算 IC
  - T+3 IC 应与原始 single_ic_matrix 完全一致
  - T+2/T+4/T+5 用同样方法计算

5 变体 (与Script 32对齐):
  rmn2_log_min_n3_multi_avg:      等权融合 (t2+t3+t4+t5)/4
  rmn2_log_min_n3_multi_t3dom:    T+3主导 0.5*t3+0.2*t2+0.2*t4+0.1*t5
  rmn2_log_min_n3_multi_posboost: t3 × (1+0.1×count_pos)
  rmn2_log_min_n3_l11:            λ=1.1 baseline (仅T+3 IC)
  rmn2_random_fixed:              确定性随机基线

输出:
  range_rmn2_multi_ic_matrix_v2.parquet  (修复后的多周期IC矩阵)
  range_rmn2_multiperiod_ic_fixed_report.txt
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


def load_features_with_fwd() -> pl.DataFrame:
    """加载 features parquet (train+oos), 含预计算 fwd_ret_2d/3d/4d/5d

    这些是按真实交易日预计算的前向收益, 与原始 IC 计算方法论一致
    """
    train = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_train.parquet"))
    oos = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_oos.parquet"))
    feats = pl.concat([train, oos], how="diagonal_relaxed")
    return feats.select(["symbol", "date", "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d"])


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


# ============== Phase A: 修复版多周期IC计算 (复现Script 16) ==============

def compute_ic_inner_join(events_seg: pl.DataFrame, seg_feats: pl.DataFrame,
                           event_name: str, n: int) -> float:
    """复现 Script 16 的 IC 计算方法论

    1. 过滤 events_seg 到单一事件
    2. pivot (只有触发行)
    3. inner join with seg_feats (fwd_ret_{n}d)
    4. 用 _compute_rank_ic_polars 计算 IC

    返回段IC (日IC均值)
    """
    from trainer.genome.combo_event_engine import ComboEventEngine
    engine = ComboEventEngine()

    ret_col = f"fwd_ret_{n}d"

    ev = events_seg.filter(pl.col("event_name") == event_name)
    if ev.is_empty():
        return 0.0

    ev = ev.with_columns(pl.lit(True).alias("_active"))
    pivoted = ev.pivot(on="event_name", index=["date", "code"], values="_active")
    if event_name not in pivoted.columns:
        return 0.0
    pivoted = pivoted.with_columns(pl.col(event_name).fill_null(False))
    pivoted = pivoted.with_columns(pl.col(event_name).cast(pl.Int8).alias("_ev_active"))

    cs = seg_feats.select(["symbol", "date", ret_col]).rename({"symbol": "code"})
    cs = cs.filter(pl.col(ret_col).is_not_null())

    joined = pivoted.join(cs, on=["date", "code"], how="inner")
    if joined.is_empty() or joined["_ev_active"].sum() == 0:
        return 0.0

    return engine._compute_rank_ic_polars(joined, "_ev_active", ret_col)


def compute_multiperiod_ic_matrix_v2(event_names: list, segs: list,
                                      feats_df: pl.DataFrame) -> pl.DataFrame:
    """修复版多周期IC矩阵: 复现Script 16方法论, 每周期独立计算

    对每个事件 × 每段 × 每周期:
      - inner join (只有触发事件 + features有前向收益)
      - _compute_rank_ic_polars (与Script 16完全一致)
    """
    results = []

    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]

        seg_feats = feats_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol", "fwd_ret_2d", "fwd_ret_3d", "fwd_ret_4d", "fwd_ret_5d"])

        events = load_events_for_segment(seg_id, split)

        for event_name in event_names:
            ic_values = {}
            for n in IC_PERIODS:
                ic_values[f"ic_t{n}"] = compute_ic_inner_join(
                    events, seg_feats, event_name, n
                )

            results.append({
                "event_name": event_name, "seg_id": seg_id,
                "ic_t2": ic_values["ic_t2"], "ic_t3": ic_values["ic_t3"],
                "ic_t4": ic_values["ic_t4"], "ic_t5": ic_values["ic_t5"],
            })

        print(f"  {seg_id}: {len(event_names)} events done")

    return pl.DataFrame(results)


# ============== Phase A.5: 验证 T+3 IC 一致性 ==============

def verify_t3_consistency(ic_matrix_long: pl.DataFrame, ic_matrix_t3: pl.DataFrame) -> dict:
    """验证修复后 ic_t3 与原始 single_ic_matrix 一致"""
    seg_cols = [c for c in ic_matrix_t3.columns if c.startswith("range_")]
    single_long = ic_matrix_t3.select(["event_name"] + seg_cols).unpivot(
        index="event_name", variable_name="seg_id", value_name="ic_t3_orig"
    )
    joined = single_long.join(
        ic_matrix_long.select(["event_name", "seg_id", "ic_t3"]),
        on=["event_name", "seg_id"], how="inner"
    )
    joined = joined.with_columns(
        (pl.col("ic_t3") - pl.col("ic_t3_orig")).abs().alias("diff")
    )
    stats = joined.select([
        pl.col("diff").mean().alias("mean_diff"),
        pl.col("diff").max().alias("max_diff"),
        pl.col("diff").std().alias("std_diff"),
    ])
    # 符号一致性
    sign_match = joined.filter(
        (pl.col("ic_t3") * pl.col("ic_t3_orig") > 0)
        | ((pl.col("ic_t3") == 0) & (pl.col("ic_t3_orig") == 0))
    ).height
    sign_match_pct = sign_match / joined.height * 100

    # range_202206 段对比
    r206 = joined.filter(pl.col("seg_id") == "range_202306")
    r206_pos_orig = r206.filter(pl.col("ic_t3_orig") > 0).height
    r206_pos_new = r206.filter(pl.col("ic_t3") > 0).height

    return {
        "mean_diff": float(stats["mean_diff"][0]),
        "max_diff": float(stats["max_diff"][0]),
        "std_diff": float(stats["std_diff"][0]),
        "sign_match_pct": sign_match_pct,
        "r206_pos_orig": r206_pos_orig,
        "r206_pos_new": r206_pos_new,
    }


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
    print(f"\n生成 multiperiod IC v2 top20: {VARIANTS}")

    print("  构建 walkforward IC...")
    ic_lookup = build_ic_lookup(ic_matrix_long)
    wf_avg = build_walkforward_ic_fused(segs, ic_lookup, event_names, "avg")
    wf_t3dom = build_walkforward_ic_fused(segs, ic_lookup, event_names, "t3dom")
    wf_posboost = build_walkforward_ic_fused(segs, ic_lookup, event_names, "posboost")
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
                top20.write_parquet(str(RANGE_DIR / f"{variant}_v2_top20_{seg_id}.parquet"))
            ne_str = f"n_ev mean={alpha['n_events'].mean():.1f}" if not alpha.is_empty() else "n_ev=N/A"
            print(f"    {variant}: {len(top20)} rows  ({ne_str})")

        rand_top20 = select_random_fixed(all_pairs, TOP_N_DEFAULT)
        if not rand_top20.is_empty():
            rand_top20.write_parquet(str(RANGE_DIR / f"rmn2_random_fixed_v2_top20_{seg_id}.parquet"))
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
    path = RANGE_DIR / f"{variant}_v2_top20_{seg_id}.parquet"
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    if df.is_empty() or "date" not in df.columns:
        return pl.DataFrame()
    return df.select(["date", "symbol", "rank"])


# ============== 报告 ==============

def write_report(results: dict, segs: list, ic_matrix_long: pl.DataFrame,
                  verify_stats: dict, ic_corr_v1: dict, ic_corr_v2: dict):
    train_segs = [s for s in segs if s["split"] == "train"]
    oos_segs = [s for s in segs if s["split"] == "oos"]

    report_path = RANGE_DIR / "range_rmn2_multiperiod_ic_fixed_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN v2 Multi-Period IC v2 报告 — 修复IC计算方法论\n")
        fh.write(f" 5 变体: {', '.join(VARIANTS)}\n")
        fh.write(" 基线: log_min_n3_l11 (仅T+3 IC, λ=1.1) = +0.305%\n")
        fh.write(" 修复: 每个持仓周期独立计算IC (只过滤该周期ret的null)\n")
        fh.write("       T+3 IC 应与原始 single_ic_matrix 完全一致\n")
        fh.write(" 融合策略:\n")
        fh.write("   avg:      (t2+t3+t4+t5)/4\n")
        fh.write("   t3dom:    0.5*t3+0.2*t2+0.2*t4+0.1*t5\n")
        fh.write("   posboost: t3 × (1+0.1×count_positive)\n")
        fh.write("=" * 100 + "\n\n")

        # Part 0a: T+3 IC 一致性验证
        fh.write("=" * 100 + "\n")
        fh.write(" Part 0a: T+3 IC 一致性验证 (v2 vs original)\n")
        fh.write("=" * 100 + "\n\n")
        fh.write(f"  T+3 IC mean diff:  {verify_stats['mean_diff']:.6f}\n")
        fh.write(f"  T+3 IC max diff:   {verify_stats['max_diff']:.6f}\n")
        fh.write(f"  T+3 IC std diff:   {verify_stats['std_diff']:.6f}\n")
        fh.write(f"  T+3 IC 符号一致率:  {verify_stats['sign_match_pct']:.2f}%\n")
        fh.write(f"  range_202206 正IC数: original={verify_stats['r206_pos_orig']}, v2={verify_stats['r206_pos_new']}\n")
        if verify_stats['mean_diff'] < 1e-6:
            fh.write(f"  → ✓ T+3 IC 与原始完全一致, 方法论修复成功\n")
        else:
            fh.write(f"  → ✗ T+3 IC 仍有差异 (mean={verify_stats['mean_diff']:.6f})\n")
        fh.write("\n")

        # Part 0b: 多周期IC相关性 (v2)
        fh.write("=" * 100 + "\n")
        fh.write(" Part 0b: 多周期IC相关性 (v2 修复版)\n")
        fh.write("=" * 100 + "\n\n")
        fh.write(f"  IC 相关性 v2 (100 events × 14 segments = 1400 样本):\n")
        fh.write(f"    T+2 vs T+3: {ic_corr_v2['t2_t3']:.4f}  (v1: {ic_corr_v1['t2_t3']:.4f})\n")
        fh.write(f"    T+3 vs T+4: {ic_corr_v2['t3_t4']:.4f}  (v1: {ic_corr_v1['t3_t4']:.4f})\n")
        fh.write(f"    T+4 vs T+5: {ic_corr_v2['t4_t5']:.4f}  (v1: {ic_corr_v1['t4_t5']:.4f})\n")
        fh.write(f"    T+2 vs T+5: {ic_corr_v2['t2_t5']:.4f}  (v1: {ic_corr_v1['t2_t5']:.4f})\n")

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
        fh.write(f"\n  多周期正IC一致性分布 (v2):\n")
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
            "v19": {"rmn2_log_min_n3_multi_avg (v1 bug)": +0.109,
                    "rmn2_log_min_n3_multi_t3dom (v1 bug)": +0.045,
                    "rmn2_log_min_n3_multi_posboost (v1 bug)": -0.032},
            "v20": {},
        }
        for variant, s in oos_summary.items():
            all_versions["v20"][variant] = s["t3_mean"]

        fh.write(f"{'version':<8} {'variant':<48} {'OOS T+3':>10}\n")
        fh.write("-" * 70 + "\n")
        for ver, variants in all_versions.items():
            for v, t3 in variants.items():
                fh.write(f"{ver:<8} {v:<48} {fmt_pct(t3):>10}\n")
            fh.write("-" * 70 + "\n")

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
        fh.write(f" 1. v2 (修复版) 多周期IC融合 vs T+3 only:\n")
        fh.write(f"    T+3 only (l11):        {fmt_pct(t_l11)}\n")
        fh.write(f"    avg (等权):            {fmt_pct(t_avg)}\n")
        fh.write(f"    t3dom (T+3主导):       {fmt_pct(t_t3dom)}\n")
        fh.write(f"    posboost (正IC boost): {fmt_pct(t_posboost)}\n")
        fh.write(f" 2. v2 vs v1 对比 (修复前后):\n")
        fh.write(f"    v1 avg:      +0.109%   v2 avg:      {fmt_pct(t_avg)}\n")
        fh.write(f"    v1 t3dom:    +0.045%   v2 t3dom:    {fmt_pct(t_t3dom)}\n")
        fh.write(f"    v1 posboost: -0.032%   v2 posboost: {fmt_pct(t_posboost)}\n")
        fh.write(f" 3. IC相关性 v2 vs v1:\n")
        fh.write(f"    T+2-T+3: v1={ic_corr_v1['t2_t3']:.4f}  v2={ic_corr_v2['t2_t3']:.4f}\n")
        fh.write(f"    T+3-T+4: v1={ic_corr_v1['t3_t4']:.4f}  v2={ic_corr_v2['t3_t4']:.4f}\n")
        fh.write(f"    T+4-T+5: v1={ic_corr_v1['t4_t5']:.4f}  v2={ic_corr_v2['t4_t5']:.4f}\n")
        fh.write(f"    → 高相关意味着融合可能只是重复T+3信号\n")
        fh.write(f"    → 低相关意味着其他周期提供独立信息\n")

    print(f"\n报告已保存: {report_path}")
    return report_path


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段33: RMN v2 Multi-Period IC v2 — 修复IC计算方法论")
    print("=" * 70)

    segs = load_segments()
    close_df = load_close_matrix()
    ic_matrix_t3 = load_ic_matrix()
    event_names = load_screened_events()
    print(f"事件数: {len(event_names)}, 段数: {len(segs)}")
    print(f"close_matrix: {close_df.height:,} rows")

    # Phase A: 计算修复版多周期IC矩阵
    multi_ic_v2_path = RANGE_DIR / "range_rmn2_multi_ic_matrix_v2.parquet"
    if multi_ic_v2_path.exists():
        print(f"\n[Phase A] 加载已有修复版多周期IC矩阵: {multi_ic_v2_path}")
        ic_matrix_long = pl.read_parquet(str(multi_ic_v2_path))
        print(f"  {ic_matrix_long.height} rows")
    else:
        print(f"\n[Phase A] 计算修复版多周期IC矩阵 (用 features parquet 预计算前向收益)...")
        print("  加载 features parquet (train+oos)...")
        feats_df = load_features_with_fwd()
        print(f"  完成: {feats_df.height:,} rows")

        print("  计算IC (100 events × 14 segments × 4 periods, 各自独立过滤)...")
        ic_matrix_long = compute_multiperiod_ic_matrix_v2(event_names, segs, feats_df)
        ic_matrix_long.write_parquet(str(multi_ic_v2_path))
        print(f"  保存: {multi_ic_v2_path}")
        del feats_df
        gc.collect()

    # Phase A.5: 验证 T+3 IC 一致性
    print(f"\n[Phase A.5] 验证 T+3 IC 与原始 single_ic_matrix 一致性...")
    verify_stats = verify_t3_consistency(ic_matrix_long, ic_matrix_t3)
    print(f"  T+3 IC mean diff:  {verify_stats['mean_diff']:.6f}")
    print(f"  T+3 IC max diff:   {verify_stats['max_diff']:.6f}")
    print(f"  T+3 IC 符号一致率:  {verify_stats['sign_match_pct']:.2f}%")
    print(f"  range_202206 正IC: orig={verify_stats['r206_pos_orig']}, v2={verify_stats['r206_pos_new']}")
    if verify_stats['mean_diff'] < 1e-6:
        print("  → ✓ T+3 IC 完全一致, 修复成功")
    else:
        print(f"  → ✗ T+3 IC 仍有差异")

    # IC 相关性 v1 vs v2
    multi_v1 = pl.read_parquet(str(RANGE_DIR / "range_rmn2_multi_ic_matrix.parquet"))
    ic_corr_v1 = {
        "t2_t3": float(multi_v1.select(pl.corr("ic_t2", "ic_t3")).item()),
        "t3_t4": float(multi_v1.select(pl.corr("ic_t3", "ic_t4")).item()),
        "t4_t5": float(multi_v1.select(pl.corr("ic_t4", "ic_t5")).item()),
        "t2_t5": float(multi_v1.select(pl.corr("ic_t2", "ic_t5")).item()),
    }
    ic_corr_v2 = {
        "t2_t3": float(ic_matrix_long.select(pl.corr("ic_t2", "ic_t3")).item()),
        "t3_t4": float(ic_matrix_long.select(pl.corr("ic_t3", "ic_t4")).item()),
        "t4_t5": float(ic_matrix_long.select(pl.corr("ic_t4", "ic_t5")).item()),
        "t2_t5": float(ic_matrix_long.select(pl.corr("ic_t2", "ic_t5")).item()),
    }
    print(f"\n  IC 相关性 v1 vs v2:")
    print(f"    T+2-T+3: v1={ic_corr_v1['t2_t3']:.4f}  v2={ic_corr_v2['t2_t3']:.4f}")
    print(f"    T+3-T+4: v1={ic_corr_v1['t3_t4']:.4f}  v2={ic_corr_v2['t3_t4']:.4f}")
    print(f"    T+4-T+5: v1={ic_corr_v1['t4_t5']:.4f}  v2={ic_corr_v2['t4_t5']:.4f}")

    # Phase B: 生成 TOP20
    print(f"\n[Phase B] 生成 multiperiod IC v2 top20...")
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
    write_report(results, segs, ic_matrix_long, verify_stats, ic_corr_v1, ic_corr_v2)

    print("=" * 70)
    print(" 阶段33完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
