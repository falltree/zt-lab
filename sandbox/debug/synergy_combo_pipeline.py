"""
ACOS 2.1 Synergy Combo Discovery - v3

Combo搜索策略 (按用户要求):
  Search 1: TRAJ 非正IC事件(~410) 内部combo → 发现synergy (neg_to_pos等)
  Search 2: L1L2 非正IC事件(~214) 内部combo → 发现synergy
  Search 3: L1L2 非正IC事件(~214) × TRAJ 正IC事件(~50) → 跨层synergy

高效方法:
  - 轨迹/事件只计算一次, 缓存到磁盘
  - ret_df共享, 不重复计算
  - 分批处理列, 内存峰值<3GB
  - Synergy判定: 4种类型 (neg_to_pos, weak_to_strong, amplified, mixed_to_pos)
"""
import sys
import gc
import time
import json
from datetime import datetime
from itertools import combinations
from typing import Dict, List, Tuple

import polars as pl
import numpy as np

sys.path.insert(0, "/home/falltree/zt-lab")

from core.path_guard import PathGuard

# ============================================================
# 配置
# ============================================================
CACHE_DIR = PathGuard.get_project_root() / "sandbox" / "debug" / "event_cache"
BATCH_SIZE = 40          # 每批处理列数
SYNERGY_IC_THRESHOLD = 0.002
MIN_SUPPORT = 5
IC_FILTER = 0.0003       # IC绝对值过滤阈值

_BULL_KW = ["oversold", "bounce", "decel_bull", "div_build_bull", "sync_bull",
            "compression_setup", "positive", "rising", "strong", "bullish", "surge",
            "above", "recovering", "trending", "golden"]
_BEAR_KW = ["overbought", "collapse", "decel_bear", "div_build_bear", "sync_bear",
            "negative", "falling", "weak", "bearish", "dry", "below",
            "exhausting", "decline", "extreme_high", "squeeze", "death"]


# ============================================================
# 工具函数
# ============================================================
def _infer_direction(name):
    n = name.lower()
    for kw in _BULL_KW:
        if kw in n: return "bull"
    for kw in _BEAR_KW:
        if kw in n: return "bear"
    return "neutral"


def _infer_layer(name):
    if name.startswith("L3_"): return "L3"
    if name.startswith("L4_"): return "L4"
    if name.startswith("trj_"): return "TRAJ"
    return "L1L2"


def _file_year(path) -> int:
    for p in path.parts:
        if p.startswith("year="):
            return int(p.split("=")[1])
    return 0


def _compute_ic(df, ev_col, ret_col="fwd_ret_5d", min_n=30, min_active=0):
    """计算截面IC (Spearman rank correlation, 按日平均)"""
    valid = df.filter(
        pl.col(ret_col).is_not_null()
        & pl.col(ev_col).is_not_null()
        & pl.col(ev_col).is_finite()
    )
    if valid.height == 0:
        return 0.0, 0.0, 0
    daily = (
        valid.group_by("date")
        .agg([
            pl.corr(pl.col(ev_col).cast(pl.Float64), pl.col(ret_col).cast(pl.Float64),
                    method="spearman").alias("_ic"),
            (pl.col(ev_col) > 0).sum().cast(pl.Int32).alias("_n_active"),
            pl.len().alias("_n_total"),
        ])
        .filter((pl.col("_n_total") >= min_n) & (pl.col("_n_active") >= min_active)
                & pl.col("_ic").is_not_null() & pl.col("_ic").is_finite())
    )
    support = daily.height
    if support < 5:
        return 0.0, 0.0, 0
    mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
    stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)
    return mean_ic, stability, support


def _check_synergy(combo_ic, ic_a, ic_b):
    """判定synergy类型"""
    if combo_ic <= 0:
        return False, "none"
    if ic_a < 0 and ic_b < 0:
        return True, "neg_to_pos"
    elif abs(ic_a) < SYNERGY_IC_THRESHOLD and abs(ic_b) < SYNERGY_IC_THRESHOLD and combo_ic > SYNERGY_IC_THRESHOLD:
        return True, "weak_to_strong"
    elif combo_ic > max(ic_a, ic_b) and combo_ic > SYNERGY_IC_THRESHOLD:
        return True, "amplified"
    elif (ic_a < 0 or ic_b < 0) and combo_ic > SYNERGY_IC_THRESHOLD:
        return True, "mixed_to_pos"
    return False, "none"


def _make_combo_record(ev_a, ev_b, ic_a, ic_b, combo_ic, combo_stab, combo_sup, cross_layer, synergy_type):
    improve_ratio = combo_ic / max(abs(ic_a), abs(ic_b), 0.001)
    return {
        "event_a": ev_a, "event_b": ev_b,
        "ic_a": round(ic_a, 6), "ic_b": round(ic_b, 6),
        "combo_ic": round(combo_ic, 6),
        "combo_stability": round(combo_stab, 4),
        "combo_support": combo_sup,
        "improve_ratio": round(improve_ratio, 4),
        "cross_layer": cross_layer,
        "direction": _infer_direction(ev_a + ev_b),
        "synergy_type": synergy_type,
    }


# ============================================================
# Step 1: 加载数据
# ============================================================
def load_cs_with_close(years=1):
    print("\n" + "=" * 60)
    print("Step 1: Loading data")
    print("=" * 60)

    cs_base = PathGuard.get_cs_path("daily")
    raw_base = PathGuard.get_raw_path("daily")
    cutoff_year = datetime.now().year - years

    cs_files = sorted(cs_base.glob("**/data.parquet"))
    recent_cs = [f for f in cs_files if _file_year(f) >= cutoff_year]
    cs_dfs = [PathGuard.read_parquet(f) for f in recent_cs]
    cs_df = pl.concat(cs_dfs, how="diagonal_relaxed")
    del cs_dfs; gc.collect()

    raw_files = sorted(raw_base.glob("**/data.parquet"))
    recent_raw = [f for f in raw_files if _file_year(f) >= cutoff_year]
    close_dfs = [PathGuard.read_parquet(f, columns=["symbol", "date", "close"]) for f in recent_raw]
    close_df = pl.concat(close_dfs, how="diagonal_relaxed")
    del close_dfs; gc.collect()

    cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
    del close_df; gc.collect()

    cs_df = cs_df.filter(pl.col("close").is_not_null())
    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d"),
        (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1).alias("fwd_ret_1d"),
    ])

    print(f"  {cs_df.height:,} rows, {cs_df['date'].min()} ~ {cs_df['date'].max()}")
    return cs_df


# ============================================================
# Step 2: 计算IC + 保存事件宽表到磁盘
# ============================================================
def compute_ic_and_cache(cs_df):
    """计算所有事件IC，同时将事件宽表保存到磁盘"""
    print("\n" + "=" * 60)
    print("Step 2: Computing IC + caching event tables")
    print("=" * 60)

    PathGuard.ensure_dir(CACHE_DIR)

    # ret_df: 共享的收益数据, 后续combo阶段复用
    ret_df = cs_df.select([
        pl.col("symbol").alias("code"), "date", "fwd_ret_5d"
    ]).filter(pl.col("fwd_ret_5d").is_not_null())
    PathGuard.write_parquet(ret_df, CACHE_DIR / "ret_df.parquet")
    print(f"  Cached ret_df: {ret_df.height:,} rows")

    all_ic = []

    # ---- Phase A: Trajectory ----
    print("\n  Phase A: Trajectory IC + cache...")
    t0 = time.time()
    from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
    traj = TrajectoryEngine.compute(cs_df)
    feat_cols = [c for c in traj.columns if c not in ("date", "code")]
    print(f"    {len(feat_cols)} continuous features")

    # 离散化: Q25→LO, Q75→HI (0/1变量, 用于AND combo)
    discretize_exprs = []
    discretized_names = []
    for col_name in feat_cols:
        q75 = traj.select(pl.col(col_name).quantile(0.75)).item()
        q25 = traj.select(pl.col(col_name).quantile(0.25)).item()
        if q75 is None or q25 is None or q75 == q25:
            continue
        hi_name = f"{col_name}_HI"
        discretize_exprs.append(
            pl.when(pl.col(col_name) > q75).then(1.0).otherwise(0.0).cast(pl.Float32).alias(hi_name)
        )
        discretized_names.append(hi_name)
        lo_name = f"{col_name}_LO"
        discretize_exprs.append(
            pl.when(pl.col(col_name) < q25).then(1.0).otherwise(0.0).cast(pl.Float32).alias(lo_name)
        )
        discretized_names.append(lo_name)

    traj_discrete = traj.with_columns(discretize_exprs)
    traj_discrete = traj_discrete.select(["date", "code"] + discretized_names)
    traj_discrete = traj_discrete.with_columns([
        pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in discretized_names
    ])
    PathGuard.write_parquet(traj_discrete, CACHE_DIR / "traj_discrete.parquet")
    print(f"    Cached {len(discretized_names)} discretized features")

    # 计算连续特征IC (分批, 内存安全)
    for bs in range(0, len(feat_cols), BATCH_SIZE):
        batch = feat_cols[bs:bs+BATCH_SIZE]
        batch_traj = traj.select(["date", "code"] + batch)
        joined = batch_traj.join(ret_df, on=["date", "code"], how="inner")
        del batch_traj
        for feat in batch:
            ic, stab, sup = _compute_ic(joined, feat, "fwd_ret_5d", min_active=0)
            if abs(ic) > IC_FILTER:
                all_ic.append({"event_name": feat, "ic": round(ic, 6),
                              "stability": round(stab, 4), "support": sup,
                              "layer": "TRAJ", "direction": _infer_direction(feat)})
        del joined; gc.collect()

    del traj, traj_discrete; gc.collect()
    traj_count = sum(1 for r in all_ic if r['layer'] == 'TRAJ')
    traj_pos = sum(1 for r in all_ic if r['layer'] == 'TRAJ' and r['ic'] > 0)
    print(f"    TRAJ: {traj_count} events ({traj_pos} pos) ({time.time()-t0:.1f}s)")

    # ---- Phase B: Enhanced (L1L2) ----
    print("\n  Phase B: Enhanced L1L2 IC + cache...")
    t0 = time.time()
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    events = EnhancedEventEngine.compute_events(cs_df)
    event_cols = [c for c in events.columns if c not in ("date", "code")]
    print(f"    {len(event_cols)} events")

    PathGuard.write_parquet(events, CACHE_DIR / "enhanced.parquet")
    print(f"    Cached {len(event_cols)} enhanced events")

    for bs in range(0, len(event_cols), BATCH_SIZE):
        batch = event_cols[bs:bs+BATCH_SIZE]
        batch_events = events.select(["date", "code"] + batch)
        joined = batch_events.join(ret_df, on=["date", "code"], how="inner")
        del batch_events
        for ev in batch:
            ic, stab, sup = _compute_ic(joined, ev, "fwd_ret_5d")
            if abs(ic) > IC_FILTER:
                all_ic.append({"event_name": ev, "ic": round(ic, 6),
                              "stability": round(stab, 4), "support": sup,
                              "layer": _infer_layer(ev), "direction": _infer_direction(ev)})
        del joined; gc.collect()

    del events; gc.collect()
    l12_count = sum(1 for r in all_ic if r['layer'] == 'L1L2')
    l12_pos = sum(1 for r in all_ic if r['layer'] == 'L1L2' and r['ic'] > 0)
    print(f"    L1L2: {l12_count} events ({l12_pos} pos) ({time.time()-t0:.1f}s)")

    # ---- Phase C: Critical (L3) ----
    print("\n  Phase C: Critical L3 IC + cache...")
    t0 = time.time()
    from trainer.genome.critical_event_engine import CriticalEventEngine
    critical = CriticalEventEngine.compute_events(cs_df)
    if not critical.is_empty():
        critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))
        pivoted = critical.pivot(on="event_name", index=["date", "code"],
                                values="intensity", aggregate_function="max")
        ev_cols = [c for c in pivoted.columns if c not in ("date", "code")]
        pivoted = pivoted.with_columns([
            pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols
        ])
        PathGuard.write_parquet(pivoted, CACHE_DIR / "critical.parquet")
        print(f"    Cached {len(ev_cols)} critical events")

        joined = pivoted.join(ret_df, on=["date", "code"], how="inner")
        del pivoted; gc.collect()
        for ev in ev_cols:
            ic, stab, sup = _compute_ic(joined, ev, "fwd_ret_5d")
            if abs(ic) > IC_FILTER:
                all_ic.append({"event_name": ev, "ic": round(ic, 6),
                              "stability": round(stab, 4), "support": sup,
                              "layer": "L3", "direction": _infer_direction(ev)})
        del joined; gc.collect()
    del critical; gc.collect()
    l3_count = sum(1 for r in all_ic if r['layer'] == 'L3')
    l3_pos = sum(1 for r in all_ic if r['layer'] == 'L3' and r['ic'] > 0)
    print(f"    L3: {l3_count} events ({l3_pos} pos) ({time.time()-t0:.1f}s)")

    ic_df = pl.DataFrame(all_ic).sort("ic", descending=True)

    print("\n  IC Summary:")
    for layer in ["TRAJ", "L1L2", "L3"]:
        layer_df = ic_df.filter(pl.col("layer") == layer)
        pos = layer_df.filter(pl.col("ic") > 0).height
        neg = layer_df.filter(pl.col("ic") <= 0).height
        print(f"    {layer}: {layer_df.height} events ({pos} pos, {neg} non-pos)")

    return ic_df


# ============================================================
# Step 3: Synergy Combo Discovery (从缓存读取, 分批处理)
# ============================================================
def discover_synergy_combos(ic_df):
    """从缓存的事件宽表中发现synergy combos

    搜索策略 (按用户要求):
      Search 1: TRAJ 非正IC事件 内部combo (neg_to_pos, weak_to_strong等)
      Search 2: L1L2 非正IC事件 内部combo
      Search 3: L1L2 非正IC事件 × TRAJ 正IC事件 跨层combo
    """
    print("\n" + "=" * 60)
    print("Step 3: Synergy Combo Discovery")
    print("=" * 60)

    # 分类事件
    traj_ic = ic_df.filter(pl.col("layer") == "TRAJ")
    l12_ic = ic_df.filter(pl.col("layer") == "L1L2")

    traj_pos_names = traj_ic.filter(pl.col("ic") > 0).sort("ic", descending=True)["event_name"].to_list()
    traj_non_pos_names = traj_ic.filter(pl.col("ic") <= 0).sort(
        pl.col("ic").abs(), descending=True)["event_name"].to_list()
    l12_pos_names = l12_ic.filter(pl.col("ic") > 0).sort("ic", descending=True)["event_name"].to_list()
    l12_non_pos_names = l12_ic.filter(pl.col("ic") <= 0).sort(
        pl.col("ic").abs(), descending=True)["event_name"].to_list()

    print(f"  TRAJ: {len(traj_pos_names)} pos, {len(traj_non_pos_names)} non-pos")
    print(f"  L1L2: {len(l12_pos_names)} pos, {len(l12_non_pos_names)} non-pos")

    # ic_map: 原始特征名 → IC
    ic_map = dict(ic_df.select("event_name", "ic").iter_rows())

    # 加载共享的ret_df
    ret_df = PathGuard.read_parquet(CACHE_DIR / "ret_df.parquet")
    print(f"  ret_df: {ret_df.height:,} rows")

    all_combos = []

    # ---- Search 1: TRAJ 非正IC事件 内部combo ----
    # 将原始特征名映射到离散化列名 (HI/LO)
    traj_disc_non_pos = []
    for name in traj_non_pos_names:
        traj_disc_non_pos.append(f"{name}_HI")
        traj_disc_non_pos.append(f"{name}_LO")

    # 更新ic_map: 离散化事件继承原始IC
    for name in traj_non_pos_names:
        ic_map[f"{name}_HI"] = ic_map.get(name, 0)
        ic_map[f"{name}_LO"] = ic_map.get(name, 0)

    if len(traj_disc_non_pos) >= 2:
        print(f"\n  Search 1: TRAJ non-pos internal combos ({len(traj_disc_non_pos)} cols)...")
        combos = _search_combos_batched(
            CACHE_DIR / "traj_discrete.parquet",
            traj_disc_non_pos,
            ret_df,
            ic_map,
            "TRAJ_internal"
        )
        all_combos.extend(combos)

    # ---- Search 2: L1L2 非正IC事件 内部combo ----
    if len(l12_non_pos_names) >= 2:
        print(f"\n  Search 2: L1L2 non-pos internal combos ({len(l12_non_pos_names)} cols)...")
        combos = _search_combos_batched(
            CACHE_DIR / "enhanced.parquet",
            l12_non_pos_names,
            ret_df,
            ic_map,
            "L1L2_internal"
        )
        all_combos.extend(combos)

    # ---- Search 3: L1L2 非正IC × TRAJ 正IC 跨层combo ----
    # TRAJ正IC事件也映射到离散化列名
    traj_disc_pos = []
    for name in traj_pos_names:
        traj_disc_pos.append(f"{name}_HI")
        traj_disc_pos.append(f"{name}_LO")
    for name in traj_pos_names:
        ic_map[f"{name}_HI"] = ic_map.get(name, 0)
        ic_map[f"{name}_LO"] = ic_map.get(name, 0)

    if traj_disc_pos and l12_non_pos_names:
        print(f"\n  Search 3: TRAJ pos ({len(traj_disc_pos)}) × L1L2 non-pos ({len(l12_non_pos_names)})...")
        combos = _search_cross_combos(
            CACHE_DIR / "traj_discrete.parquet",
            CACHE_DIR / "enhanced.parquet",
            traj_disc_pos,
            l12_non_pos_names,
            ret_df,
            ic_map,
            "TRAJ_pos_x_L1L2_nonpos"
        )
        all_combos.extend(combos)

    if not all_combos:
        print("\n  No synergy combos found!")
        return pl.DataFrame()

    combo_df = pl.DataFrame(all_combos).sort("combo_ic", descending=True)

    print(f"\n  Total synergy combos: {combo_df.height}")
    print("\n  Top synergy combos:")
    for row in combo_df.head(20).iter_rows(named=True):
        print(f"    {row['event_a']:40s} (IC={row['ic_a']:+.4f})  +  "
              f"{row['event_b']:40s} (IC={row['ic_b']:+.4f})  →  "
              f"combo IC={row['combo_ic']:+.4f}  {row['synergy_type']}  {row['cross_layer']}")

    for st in ["neg_to_pos", "weak_to_strong", "amplified", "mixed_to_pos"]:
        n = combo_df.filter(pl.col("synergy_type") == st).height
        if n > 0:
            print(f"    {st}: {n}")

    return combo_df


def _get_parquet_columns(path):
    """获取parquet文件的列名 (不加载数据)"""
    import pyarrow.parquet as pq
    schema = pq.read_schema(path)
    return set(schema.names)


def _search_combos_batched(cache_path, candidate_cols, ret_df, ic_map, search_name):
    """从缓存文件中分批搜索combo (within-batch pairs)"""
    available = _get_parquet_columns(cache_path)
    valid_cols = [c for c in candidate_cols if c in available]
    print(f"    {search_name}: {len(valid_cols)}/{len(candidate_cols)} columns available")

    if len(valid_cols) < 2:
        return []

    results = []
    total_pairs = 0

    for bs in range(0, len(valid_cols), BATCH_SIZE):
        batch = valid_cols[bs:bs+BATCH_SIZE]
        batch_df = PathGuard.read_parquet(cache_path, columns=["date", "code"] + batch)
        joined = batch_df.join(ret_df, on=["date", "code"], how="inner")
        del batch_df; gc.collect()

        pairs = list(combinations(batch, 2))
        total_pairs += len(pairs)

        for ev_a, ev_b in pairs:
            combo_col = "_combo"
            pair_df = joined.select([
                "date", "fwd_ret_5d",
                pl.min_horizontal([pl.col(ev_a), pl.col(ev_b)]).alias(combo_col)
            ])
            combo_ic, combo_stab, combo_sup = _compute_ic(pair_df, combo_col, "fwd_ret_5d", min_active=1)
            del pair_df

            if combo_sup < MIN_SUPPORT:
                continue

            ic_a = ic_map.get(ev_a, 0)
            ic_b = ic_map.get(ev_b, 0)
            is_syn, syn_type = _check_synergy(combo_ic, ic_a, ic_b)
            if is_syn:
                results.append(_make_combo_record(
                    ev_a, ev_b, ic_a, ic_b, combo_ic, combo_stab, combo_sup, search_name, syn_type))

        del joined; gc.collect()

        if (bs // BATCH_SIZE) % 4 == 0:
            print(f"    Progress: {bs+len(batch)}/{len(valid_cols)} cols, "
                  f"{total_pairs} pairs evaluated, {len(results)} synergies found")

    # 跨batch搜索: 用top候选做cross-batch
    # 对每个batch的top事件, 与其他batch的top事件组合
    if len(valid_cols) > BATCH_SIZE:
        print(f"    Cross-batch search for top candidates...")
        # 选出每个batch中IC绝对值最大的5个事件
        top_per_batch = []
        for bs in range(0, len(valid_cols), BATCH_SIZE):
            batch = valid_cols[bs:bs+BATCH_SIZE]
            batch_top = sorted(batch, key=lambda c: abs(ic_map.get(c, 0)), reverse=True)[:5]
            top_per_batch.extend(batch_top)

        # 去重
        top_per_batch = list(dict.fromkeys(top_per_batch))
        print(f"    Cross-batch: {len(top_per_batch)} top candidates")

        if len(top_per_batch) >= 2:
            # 加载top候选列
            top_available = [c for c in top_per_batch if c in available]
            top_df = PathGuard.read_parquet(cache_path, columns=["date", "code"] + top_available)
            joined = top_df.join(ret_df, on=["date", "code"], how="inner")
            del top_df; gc.collect()

            cross_pairs = list(combinations(top_available, 2))
            # 排除已经在within-batch中检查过的对
            existing = set()
            for bs in range(0, len(valid_cols), BATCH_SIZE):
                batch = valid_cols[bs:bs+BATCH_SIZE]
                for a, b in combinations(batch, 2):
                    existing.add((min(a,b), max(a,b)))

            new_pairs = [(a, b) for a, b in cross_pairs if (min(a,b), max(a,b)) not in existing]
            print(f"    Cross-batch: {len(new_pairs)} new pairs")

            for ev_a, ev_b in new_pairs:
                combo_col = "_combo"
                pair_df = joined.select([
                    "date", "fwd_ret_5d",
                    pl.min_horizontal([pl.col(ev_a), pl.col(ev_b)]).alias(combo_col)
                ])
                combo_ic, combo_stab, combo_sup = _compute_ic(pair_df, combo_col, "fwd_ret_5d", min_active=1)
                del pair_df

                if combo_sup < MIN_SUPPORT:
                    continue

                ic_a = ic_map.get(ev_a, 0)
                ic_b = ic_map.get(ev_b, 0)
                is_syn, syn_type = _check_synergy(combo_ic, ic_a, ic_b)
                if is_syn:
                    results.append(_make_combo_record(
                        ev_a, ev_b, ic_a, ic_b, combo_ic, combo_stab, combo_sup, search_name, syn_type))

            del joined; gc.collect()

    print(f"    {search_name}: {len(results)} synergies found (from {total_pairs}+ pairs)")
    return results


def _search_cross_combos(cache_path_a, cache_path_b, cols_a, cols_b, ret_df, ic_map, search_name):
    """跨缓存文件搜索combo (TRAJ × L1L2)"""
    available_a = _get_parquet_columns(cache_path_a)
    available_b = _get_parquet_columns(cache_path_b)

    valid_a = [c for c in cols_a if c in available_a]
    valid_b = [c for c in cols_b if c in available_b]
    print(f"    {search_name}: {len(valid_a)} × {len(valid_b)} candidates")

    if not valid_a or not valid_b:
        return []

    # 分批加载: A侧每批20列, B侧每批20列
    results = []
    BATCH_CROSS = 20

    for bs_a in range(0, len(valid_a), BATCH_CROSS):
        batch_a = valid_a[bs_a:bs_a+BATCH_CROSS]
        df_a = PathGuard.read_parquet(cache_path_a, columns=["date", "code"] + batch_a)

        for bs_b in range(0, len(valid_b), BATCH_CROSS):
            batch_b = valid_b[bs_b:bs_b+BATCH_CROSS]
            df_b = PathGuard.read_parquet(cache_path_b, columns=["date", "code"] + batch_b)

            # Join A + B + ret
            merged = df_a.join(df_b, on=["date", "code"], how="inner")
            del df_b; gc.collect()
            joined = merged.join(ret_df, on=["date", "code"], how="inner")
            del merged; gc.collect()

            # Fill nulls
            all_ev = [c for c in batch_a + batch_b if c in joined.columns]
            joined = joined.with_columns([
                pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in all_ev
            ])

            for ev_a in batch_a:
                for ev_b in batch_b:
                    combo_col = "_combo"
                    pair_df = joined.select([
                        "date", "fwd_ret_5d",
                        pl.min_horizontal([pl.col(ev_a), pl.col(ev_b)]).alias(combo_col)
                    ])
                    combo_ic, combo_stab, combo_sup = _compute_ic(pair_df, combo_col, "fwd_ret_5d", min_active=1)
                    del pair_df

                    if combo_sup < MIN_SUPPORT:
                        continue

                    ic_a = ic_map.get(ev_a, 0)
                    ic_b = ic_map.get(ev_b, 0)
                    is_syn, syn_type = _check_synergy(combo_ic, ic_a, ic_b)
                    if is_syn:
                        results.append(_make_combo_record(
                            ev_a, ev_b, ic_a, ic_b, combo_ic, combo_stab, combo_sup, search_name, syn_type))

            del joined; gc.collect()

        del df_a; gc.collect()
        print(f"    Progress: A-batch {bs_a+len(batch_a)}/{len(valid_a)}, found {len(results)}")

    print(f"    {search_name}: {len(results)} synergies found")
    return results


# ============================================================
# Step 4: Build Species
# ============================================================
def build_species(ic_df, combo_df):
    print("\n" + "=" * 60)
    print("Step 4: Building Species with Synergy Combos")
    print("=" * 60)

    positive_singles = ic_df.filter(pl.col("ic") > 0.003)
    positive_combos = combo_df.filter(pl.col("combo_ic") > 0.003) if not combo_df.is_empty() else pl.DataFrame()

    print(f"  Positive singles (IC>0.003): {positive_singles.height}")
    print(f"  Positive combos (IC>0.003): {positive_combos.height}")

    fragments = []

    if not positive_singles.is_empty():
        single = positive_singles.with_columns([
            pl.col("event_name").alias("event_set"),
            pl.col("ic").alias("genome_ic"),
            pl.lit(1.0).alias("lift"),
            (0.35*pl.col("ic").abs() + 0.25*pl.col("stability") + 0.20*(pl.col("support").cast(pl.Float64)/500).clip(0,1) + 0.20*0.5).alias("fitness"),
            pl.lit(1).alias("n_events"),
        ]).select(["event_set","genome_ic","lift","fitness","n_events","direction"])
        fragments.append(single)

    if not positive_combos.is_empty():
        combo_genome = positive_combos.with_columns([
            (pl.col("event_a") + "+" + pl.col("event_b")).alias("event_set"),
            pl.col("combo_ic").alias("genome_ic"),
            pl.col("improve_ratio").alias("lift"),
            (0.35*pl.col("combo_ic").abs() + 0.25*pl.col("combo_stability") + 0.20*(pl.col("combo_support").cast(pl.Float64)/500).clip(0,1) + 0.20*pl.col("improve_ratio").clip(0,2)/2).alias("fitness"),
            pl.lit(2).alias("n_events"),
        ]).select(["event_set","genome_ic","lift","fitness","n_events","direction"])
        fragments.append(combo_genome)

    if not fragments:
        return pl.DataFrame()

    genome_df = pl.concat(fragments, how="diagonal_relaxed").sort("fitness", descending=True).head(100)
    genome_df = genome_df.with_columns(pl.Series("genome_id", [f"GN_{i:04d}" for i in range(1, genome_df.height+1)]))
    print(f"  Genomes: {genome_df.height}")

    # Embryo: 组合genome
    top = genome_df.head(20).rows(named=True)
    embryo_results = []
    for i, g in enumerate(top):
        regime = "bull" if g["direction"]=="bull" else "bear" if g["direction"]=="bear" else "all"
        embryo_results.append({"embryo_id": f"EM_{i+1:04d}", "genome_ids": g["genome_id"],
                              "event_union": g["event_set"], "combined_ic": g["genome_ic"],
                              "regime_affinity": regime, "fitness": g["fitness"]})

    for g1, g2 in list(combinations(top[:12], 2))[:30]:
        e1, e2 = set(g1["event_set"].split("+")), set(g2["event_set"].split("+"))
        eu = "+".join(sorted(e1|e2))
        ci = (g1["genome_ic"]+g2["genome_ic"])/2
        d = g1["direction"] if g1["direction"]!="neutral" else g2["direction"]
        regime = "bull" if d=="bull" else "bear" if d=="bear" else "all"
        fit = 0.4*abs(ci) + 0.3*(g1["fitness"]+g2["fitness"])/2 + 0.3*min(len(e1|e2)/6,1)
        embryo_results.append({"embryo_id": f"EM_{len(embryo_results)+1:04d}", "genome_ids": f"{g1['genome_id']}+{g2['genome_id']}",
                              "event_union": eu, "combined_ic": ci, "regime_affinity": regime, "fitness": fit})

    embryo_df = pl.DataFrame(embryo_results).sort("fitness", descending=True).head(50)
    print(f"  Embryos: {embryo_df.height}")

    # Species: 适配不同市场状态
    species_results = []
    for row in embryo_df.iter_rows(named=True):
        events = row["event_union"].split("+")
        ev_ic_map = {}
        for ev in events:
            m = ic_df.filter(pl.col("event_name")==ev)
            if not m.is_empty():
                ev_ic_map[ev] = float(m.select("ic").item())
        regimes = [row["regime_affinity"]] if row["regime_affinity"]!="all" else ["bull","bear","sideways","volatile"]
        for regime in regimes:
            species_results.append({"species_id": f"SP_{len(species_results)+1:04d}", "embryo_id": row["embryo_id"],
                                  "regime": regime, "event_set": row["event_union"],
                                  "event_ic_map": json.dumps(ev_ic_map), "survival_score": row["fitness"],
                                  "performance_score": row["combined_ic"], "fitness": row["fitness"], "active": True})

    species_df = pl.DataFrame(species_results).sort("fitness", descending=True).head(20)
    print(f"  Species: {species_df.height}")
    return species_df


# ============================================================
# Step 5: Replay 2022-2026 (按年计算事件, 内存安全)
# ============================================================
def replay(species_df, ic_df, start_year=2022, end_year=2026):
    print("\n" + "=" * 60)
    print(f"Step 5: Replay {start_year}-{end_year}")
    print("=" * 60)

    if species_df.is_empty():
        print("  No species")
        return pl.DataFrame()

    # 收集species用到的所有事件和IC权重
    all_event_ic = {}
    for row in species_df.filter(pl.col("active")).iter_rows(named=True):
        try:
            ic_map = json.loads(row["event_ic_map"])
            for ev, ic in ic_map.items():
                if ev not in all_event_ic or abs(ic) > abs(all_event_ic[ev]):
                    all_event_ic[ev] = ic
        except Exception:
            pass

    print(f"  Using {len(all_event_ic)} events from species")

    # 逐年处理
    daily_results = []

    for year in range(start_year, end_year + 1):
        print(f"\n  Processing year {year}...")
        t0 = time.time()

        # 加载该年CS数据
        cs_base = PathGuard.get_cs_path("daily")
        raw_base = PathGuard.get_raw_path("daily")
        cs_files = sorted(cs_base.glob("**/data.parquet"))
        raw_files = sorted(raw_base.glob("**/data.parquet"))

        year_cs = [f for f in cs_files if _file_year(f) == year]
        year_raw = [f for f in raw_files if _file_year(f) == year]

        if not year_cs:
            print(f"    No data for {year}, skipping")
            continue

        cs_dfs = [PathGuard.read_parquet(f) for f in year_cs]
        cs_df = pl.concat(cs_dfs, how="diagonal_relaxed")
        del cs_dfs; gc.collect()

        raw_dfs = [PathGuard.read_parquet(f, columns=["symbol", "date", "close"]) for f in year_raw]
        close_df = pl.concat(raw_dfs, how="diagonal_relaxed")
        del raw_dfs; gc.collect()

        cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
        del close_df; gc.collect()
        cs_df = cs_df.filter(pl.col("close").is_not_null())
        cs_df = cs_df.sort(["symbol", "date"])
        cs_df = cs_df.with_columns([
            (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1).alias("fwd_ret_1d"),
        ])

        # 计算该年事件
        event_wide = _compute_events_for_replay(cs_df, all_event_ic)
        if event_wide.is_empty():
            del cs_df; gc.collect()
            continue

        # Regime
        mkt_ret = (
            cs_df.sort(["symbol", "date"])
            .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
            .filter(pl.col("daily_ret").is_not_null())
            .group_by("date")
            .agg([pl.col("daily_ret").mean().alias("mkt_ret"), pl.col("daily_ret").std().alias("mkt_vol")])
            .sort("date")
        )
        regime_map = {}
        months = mkt_ret.with_columns([
            pl.col("date").dt.year().alias("yr"), pl.col("date").dt.month().alias("mo"),
        ]).group_by(["yr", "mo"]).agg([
            pl.col("mkt_ret").mean().alias("mean_ret"), pl.col("mkt_vol").mean().alias("mean_vol"),
        ])
        for row in months.iter_rows(named=True):
            key = f"{row['yr']}-{row['mo']:02d}"
            mr, mv = row["mean_ret"], row["mean_vol"]
            if mv and mv > 0.02: regime_map[key] = "volatile"
            elif mr and mr > 0.001: regime_map[key] = "bull"
            elif mr and mr < -0.001: regime_map[key] = "bear"
            else: regime_map[key] = "sideways"
        del mkt_ret; gc.collect()

        # 每日replay
        all_dates = (
            cs_df.select("date").unique().sort("date")
            .filter(pl.col("date").dt.year() == year)
            .to_series().to_list()
        )

        for di, dt in enumerate(all_dates):
            day_cs = cs_df.filter(pl.col("date") == dt)
            day_ev = event_wide.filter(pl.col("date") == dt)
            if day_cs.is_empty() or day_ev.is_empty():
                continue

            regime = regime_map.get(str(dt)[:7], "sideways")
            active = species_df.filter(pl.col("active") & (pl.col("regime") == regime))
            if active.is_empty():
                active = species_df.filter(pl.col("active"))
            if active.is_empty():
                continue

            day_ic = {}
            for row in active.iter_rows(named=True):
                try:
                    m = json.loads(row["event_ic_map"])
                    for ev, ic in m.items():
                        if ev not in day_ic or abs(ic) > abs(day_ic[ev]):
                            day_ic[ev] = ic
                except Exception:
                    pass
            if not day_ic:
                day_ic = all_event_ic

            avail = {c: day_ic[c] for c in day_ev.columns if c in day_ic and c not in ("date","code")}
            if not avail:
                continue

            score_exprs = [(pl.col(ev).fill_null(0.0) * ic).alias(f"_s_{ev}") for ev, ic in avail.items() if ic != 0]
            if not score_exprs:
                continue

            scored = day_ev.with_columns(score_exprs)
            sc = [c for c in scored.columns if c.startswith("_s_")]
            scored = scored.with_columns(pl.sum_horizontal(sc).alias("alpha_score"))

            alpha_df = day_cs.select([pl.col("symbol"), pl.col("fwd_ret_1d").alias("next_ret")]).join(
                scored.select(["code","alpha_score"]), left_on="symbol", right_on="code", how="left"
            ).with_columns(pl.col("alpha_score").fill_null(0.0)).filter(pl.col("next_ret").is_not_null())

            if alpha_df.height < 20:
                continue

            top20 = alpha_df.sort("alpha_score", descending=True).head(20)
            random20 = alpha_df.sample(n=min(20, alpha_df.height), seed=42)
            a_ret = float(top20.select(pl.col("next_ret").mean()).item() or 0)
            r_ret = float(random20.select(pl.col("next_ret").mean()).item() or 0)

            daily_results.append({
                "date": str(dt), "regime": regime,
                "alpha_ret": round(a_ret*100, 4), "random_ret": round(r_ret*100, 4),
                "diff": round((a_ret-r_ret)*100, 4),
            })

        del cs_df, event_wide; gc.collect()
        year_diffs = [r["diff"] for r in daily_results if r["date"].startswith(str(year))]
        if year_diffs:
            print(f"    {year}: {len(year_diffs)} days, mean diff = {np.mean(year_diffs):+.4f}% ({time.time()-t0:.1f}s)")

    if not daily_results:
        return pl.DataFrame()

    result_df = pl.DataFrame(daily_results)

    print("\n" + "=" * 60)
    print("Replay Results:")
    print("=" * 60)
    print(f"  Total days: {result_df.height}")
    print(f"  Mean alpha: {result_df['alpha_ret'].mean():.4f}%")
    print(f"  Mean random: {result_df['random_ret'].mean():.4f}%")
    print(f"  Mean diff: {result_df['diff'].mean():.4f}%")
    print(f"  Win rate: {(result_df['diff']>0).mean()*100:.1f}%")

    for regime in ["bull","bear","sideways","volatile"]:
        rd = result_df.filter(pl.col("regime")==regime)
        if rd.height > 0:
            print(f"  {regime}: {rd.height}d, diff={rd['diff'].mean():.4f}%, win={(rd['diff']>0).mean()*100:.1f}%")

    result_df = result_df.with_columns(pl.col("date").str.slice(0,4).alias("year"))
    for year in sorted(result_df["year"].unique().to_list()):
        yd = result_df.filter(pl.col("year")==year)
        print(f"  {year}: {yd.height}d, diff={yd['diff'].mean():.4f}%, win={(yd['diff']>0).mean()*100:.1f}%")

    return result_df


def _compute_events_for_replay(cs_df, all_event_ic):
    """为replay计算所需的事件宽表 (只计算species用到的列)"""
    # 判断需要哪些事件源
    needed_events = set(all_event_ic.keys())
    need_traj = any(e.startswith("trj_") for e in needed_events)
    need_enhanced = any(not e.startswith("trj_") and not e.startswith("L3_") for e in needed_events)
    need_critical = any(e.startswith("L3_") for e in needed_events)

    wide_frags = []

    if need_traj:
        try:
            from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
            traj = TrajectoryEngine.compute(cs_df)
            # 需要的列: 原始连续特征 + HI/LO离散化
            traj_cols = [c for c in traj.columns if c in needed_events]
            # 也检查离散化版本
            for ev in list(needed_events):
                if ev.endswith("_HI") or ev.endswith("_LO"):
                    orig = ev.replace("_HI", "").replace("_LO", "")
                    if orig in traj.columns and ev not in traj.columns:
                        # 需要离散化
                        q75 = traj.select(pl.col(orig).quantile(0.75)).item()
                        q25 = traj.select(pl.col(orig).quantile(0.25)).item()
                        if q75 is not None and q25 is not None and q75 != q25:
                            if ev.endswith("_HI"):
                                traj = traj.with_columns(
                                    pl.when(pl.col(orig) > q75).then(1.0).otherwise(0.0).cast(pl.Float32).alias(ev))
                            else:
                                traj = traj.with_columns(
                                    pl.when(pl.col(orig) < q25).then(1.0).otherwise(0.0).cast(pl.Float32).alias(ev))

            avail_traj = [c for c in needed_events if c in traj.columns]
            if avail_traj:
                wide_frags.append(traj.select(["date", "code"] + avail_traj))
            del traj; gc.collect()
        except Exception as e:
            print(f"    Trajectory computation failed: {e}")

    if need_enhanced:
        try:
            from trainer.genome.enhanced_event_engine import EnhancedEventEngine
            events = EnhancedEventEngine.compute_events(cs_df)
            avail_ev = [c for c in needed_events if c in events.columns]
            if avail_ev:
                wide_frags.append(events.select(["date", "code"] + avail_ev))
            del events; gc.collect()
        except Exception as e:
            print(f"    Enhanced computation failed: {e}")

    if need_critical:
        try:
            from trainer.genome.critical_event_engine import CriticalEventEngine
            critical = CriticalEventEngine.compute_events(cs_df)
            if not critical.is_empty():
                critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))
                pivoted = critical.pivot(on="event_name", index=["date", "code"],
                                        values="intensity", aggregate_function="max")
                avail_crit = [c for c in needed_events if c in pivoted.columns]
                if avail_crit:
                    wide_frags.append(pivoted.select(["date", "code"] + avail_crit))
                del pivoted; gc.collect()
            del critical; gc.collect()
        except Exception as e:
            print(f"    Critical computation failed: {e}")

    if not wide_frags:
        return pl.DataFrame()

    wide = wide_frags[0]
    for frag in wide_frags[1:]:
        wide = wide.join(frag, on=["date", "code"], how="left")
    del wide_frags; gc.collect()

    ev_cols = [c for c in wide.columns if c not in ("date", "code")]
    wide = wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])

    return wide


# ============================================================
# Main
# ============================================================
def main():
    t_start = time.time()

    # Step 1: 加载1年数据 (IC + combo发现)
    cs_df = load_cs_with_close(years=1)

    # Step 2: 计算IC + 缓存事件宽表
    ic_df = compute_ic_and_cache(cs_df)
    del cs_df; gc.collect()

    # Step 3: Synergy Combo Discovery
    combo_df = discover_synergy_combos(ic_df)

    # Step 4: Build Species
    species_df = build_species(ic_df, combo_df)

    # Step 5: Replay 2022-2026
    replay_df = replay(species_df, ic_df, 2022, 2026)

    # Save
    output_dir = PathGuard.get_project_root() / "sandbox" / "debug"
    PathGuard.ensure_dir(output_dir)
    if not ic_df.is_empty():
        PathGuard.write_parquet(ic_df, output_dir / "synergy_event_ic.parquet")
    if not combo_df.is_empty():
        PathGuard.write_parquet(combo_df, output_dir / "synergy_combos.parquet")
    if not species_df.is_empty():
        PathGuard.write_parquet(species_df, output_dir / "synergy_species.parquet")
    if not replay_df.is_empty():
        PathGuard.write_parquet(replay_df, output_dir / "synergy_replay_2022_2026.parquet")

    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
